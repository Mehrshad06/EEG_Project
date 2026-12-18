"""Transport retries only; preprocessing/cache signatures stay unchanged."""
import time,urllib.request,urllib.error,ssl,socket
import prepare_eesm23
original=urllib.request.urlopen
def open_with_retry(*args,**kwargs):
    for k in range(8):
        try:return original(*args,**kwargs)
        except (urllib.error.URLError,ssl.SSLError,socket.timeout,ConnectionError) as e:
            if isinstance(e,urllib.error.HTTPError) and e.code not in [408,429,500,502,503,504]:raise
            if k==7:raise
            print('Transport retry',k+1,type(e).__name__,flush=True);time.sleep(min(2*(k+1),12))
urllib.request.urlopen=open_with_retry
# The sole S3 version matches the pinned annex object but its MAT data
# matrix ends beyond EOF. Exclude only the verified broken object.
original_process=prepare_eesm23.process
def checked_session(ses):
    if ses=='sub-006/ses-002':
        path=prepare_eesm23.download(ses+'/eeg/sub-006_ses-002_task-sleep_acq-PSG_eeg.set')
        if prepare_eesm23.hashlib.sha256(path.read_bytes()).hexdigest()=='4a2273ea6ae8a225f1952a35aa956cf47228163b2481f28f716c0176b84e02f7':
            raise prepare_eesm23.QualityExclusion('Pinned PSG truncated: MAT data requires end offset 439671696, EOF 72836892. No paired training or scoring from this night.')
    return original_process(ses)
if __name__=='__main__':
    prepare_eesm23.process=checked_session
    prepare_eesm23.main()
