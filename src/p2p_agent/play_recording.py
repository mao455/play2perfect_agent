"""Start the audit encoder before Isaac/OpenMP threads, never fork in a control tick."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor,TimeoutError
from pathlib import Path
import json,subprocess
import imageio_ffmpeg

class EarlyVideo:
    def __init__(self,path,num_envs):
        self.path=Path(path);self.frames=0;self.dropped=0;self.failure=None;self.pending=deque();self.pool=ThreadPoolExecutor(1)
        self.stderr=self.path.with_suffix('.ffmpeg.log').open('wb')
        self.timeline=self.path.with_suffix('.frames.jsonl').open('w')
        args=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-f','rawvideo','-vcodec','rawvideo','-s',f'1344x{252*num_envs}','-pix_fmt','rgb24','-r','10','-i','-','-an','-vcodec','libx264','-pix_fmt','yuv420p','-crf','15','-preset','veryfast','-threads','1','-movflags','+frag_keyframe+empty_moov+default_base_moof','-g','10','-loglevel','warning',str(self.path)]
        # This constructor is called before importing Isaac, torch or numpy.
        self.process=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=self.stderr)
    def _encode(self,frame):
        self.process.stdin.write(frame.tobytes());self.process.stdin.flush()
    def append_data(self,frame,time_s=None):
        while self.pending and self.pending[0].done():
            try:self.pending.popleft().result()
            except BaseException as e:self.failure=repr(e)
        accepted=not self.failure and len(self.pending)<4 and self.process.poll() is None
        if accepted:
            self.pending.append(self.pool.submit(self._encode,frame));self.frames+=1
        else:self.dropped+=1
        self.timeline.write(json.dumps(dict(source_time_s=time_s,accepted=bool(accepted),video_frame=self.frames-1 if accepted else None))+'\n')
    def close(self):
        try:
            for job in self.pending:job.result(timeout=10)
            self.process.stdin.close();self.process.wait(timeout=10)
        except BaseException as e:
            self.failure=repr(e)
            if self.process.poll() is None:self.process.kill();self.process.wait(timeout=10)
        finally:
            self.pool.shutdown(wait=True,cancel_futures=True);self.stderr.close();self.timeline.close()
            self.path.with_suffix('.json').write_text(json.dumps(dict(frames=self.frames,dropped=self.dropped,failure=self.failure,encoder_returncode=self.process.returncode),indent=2))
