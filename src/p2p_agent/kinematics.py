"""Public URDF forward and differential kinematics, no simulator state."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path

class Kinematics:
    def __init__(self,spec):
        path=Path(__file__).resolve().parents[2]/'vendor/play2perfect/assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf'
        root=ET.parse(path).getroot();self.joints=[];self.names=spec['joint_names']
        children=set()
        for j in root.findall('joint'):
            origin=j.find('origin');axis=j.find('axis')
            xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            t=np.eye(4);t[:3,3]=xyz;t[:3,:3]=Rotation.from_euler('xyz',rpy).as_matrix()
            child=j.find('child').get('link');children.add(child)
            self.joints.append((j.get('name'),j.get('type'),j.find('parent').get('link'),child,t,
                np.fromstring(axis.get('xyz'),sep=' ') if axis is not None else np.array([0,0,1])))
        self.base=next(l.get('name') for l in root.findall('link') if l.get('name') not in children)
        self.base_t=np.eye(4);self.base_t[:3,3]=spec['robot_base_pos']
        q=np.array(spec['robot_base_rot']);self.base_t[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()

    def fk(self,q):
        qd=dict(zip(self.names,q));frames={self.base:self.base_t.copy()}
        remaining=list(self.joints)
        while remaining:
            rest=[]
            for name,kind,parent,child,origin,axis in remaining:
                if parent not in frames:rest.append((name,kind,parent,child,origin,axis));continue
                t=origin.copy()
                if kind in ('revolute','continuous'):
                    r=np.eye(4);r[:3,:3]=Rotation.from_rotvec(axis*qd.get(name,0.)).as_matrix();t=t@r
                frames[child]=frames[parent]@t
            if len(rest)==len(remaining):raise RuntimeError('Broken URDF tree')
            remaining=rest
        return frames

    def wrist_jacobian(self,q):
        # Public URDF screw axes give the exact geometric Jacobian in one arm
        # traversal. Finite differences previously traversed the whole hand 8x.
        if not hasattr(self,'_wrist_chain'):
            incoming={edge[3]:edge for edge in self.joints};chain=[];child='iiwa14_link_7'
            while child!=self.base:
                edge=incoming[child];chain.append(edge);child=edge[2]
            self._wrist_chain=list(reversed(chain));self._joint_index={n:i for i,n in enumerate(self.names)}
        t=self.base_t.copy();origins=[];axes=[];indices=[]
        for name,kind,parent,child,origin,axis in self._wrist_chain:
            t=t@origin
            if kind in ('revolute','continuous'):
                k=self._joint_index.get(name)
                if k is not None and k<7:
                    origins.append(t[:3,3].copy());axes.append(t[:3,:3]@axis);indices.append(k)
                r=np.eye(4);r[:3,:3]=Rotation.from_rotvec(axis*(q[k] if k is not None else 0.)).as_matrix();t=t@r
        j=np.zeros((6,7));axes=np.asarray(axes);origins=np.asarray(origins)
        j[:3,indices]=np.cross(axes,t[:3,3]-origins).T;j[3:,indices]=axes.T
        return t,j
