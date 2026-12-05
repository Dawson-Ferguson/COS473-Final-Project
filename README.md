# COS473-Final-Project
COS 473 Final project, upscaling Hubble images to the resolution of James Webb images using machine learning.


To run code download packages
python -m pip install requests astropy numpy

Model Commands

Gather data:
python Import_Query.py


Train Model:
python Model.py train --data-dir JWST_Dataset/Training --epochs 30

Continute Training if Interrupted:
python Model.py train --data-dir JWST_Dataset/Training --epochs 30 --resume

