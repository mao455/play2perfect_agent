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
        t=self.fk(q)['iiwa14_link_7'];j=np.zeros((6,7))
        for k in range(7):
            qp=q.copy();qp[k]+=1e-5;tp=self.fk(qp)['iiwa14_link_7']
            j[:3,k]=(tp[:3,3]-t[:3,3])/1e-5
            j[3:,k]=Rotation.from_matrix(tp[:3,:3]@t[:3,:3].T).as_rotvec()/1e-5
        return t,j
