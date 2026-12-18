"""Record the unchanged software environment used by the follow-up."""
import platform
import sys
import subprocess
import numpy
import scipy
import sklearn
import torch
from followup_common import HERE,utc,write_json

write_json(HERE/'ENVIRONMENT.json',{
    'utc':utc(),'python':sys.version,'platform':platform.platform(),
    'numpy':numpy.__version__,'scipy':scipy.__version__,
    'scikit_learn':sklearn.__version__,'torch':torch.__version__,
    'torch_cuda':torch.version.cuda,
    'gpu_inventory':subprocess.check_output(['nvidia-smi','--query-gpu=index,name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
    'execution':'Existing project virtual environment; GPU 0 only; no package installs.'})
print('Environment recorded.')
