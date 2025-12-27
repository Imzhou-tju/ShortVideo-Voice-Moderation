import os
import time
import logging
import numpy as np
import torch
import soundfile as sf
import onnxruntime
import torch.backends.cudnn

# Relative imports
from ..utils.vbx import features
# We need to import the ResNet models. 
# Since we moved them to src/models/vbx_resnet, we can import them dynamically or assume package structure.
# predict.py used: from models.resnet import *
from ..models.vbx_resnet.resnet import * 

torch.backends.cudnn.enabled = False
logger = logging.getLogger(__name__)

class Timer(object):
    def __init__(self, name=None):
        self.name = name

    def __enter__(self):
        self.tstart = time.time()
        if self.name:
            logger.info(f'Start: {self.name}: ')

    def __exit__(self, type, value, traceback):
        if self.name:
            logger.info(f'End:   {self.name}: Elapsed: {time.time() - self.tstart} seconds')
        else:
            logger.info(f'End:   {self.name}: ')

def get_embedding(fea, model, label_name=None, input_name=None, backend='pytorch', device='cpu'):
    if backend == 'pytorch':
        data = torch.from_numpy(fea).to(device)
        data = data[None, :, :]
        data = torch.transpose(data, 1, 2)
        spk_embeds = model(data)
        return spk_embeds.data.cpu().numpy()[0]
    elif backend == 'onnx':
        return model.run([label_name],
                         {input_name: fea.astype(np.float32).transpose()
                         [np.newaxis, :, :]})[0].squeeze()

class XVectorExtractor:
    def __init__(self, weights, backend='onnx', device_name='cpu'):
        self.weights = weights
        self.backend = backend
        self.device = torch.device('cuda') if device_name == 'gpu' and torch.cuda.is_available() else torch.device('cpu')
        
        self.model = None
        self.label_name = None
        self.input_name = None
        
        self._load_model()
        
    def _load_model(self):
        if self.backend == 'onnx':
            sess_options = onnxruntime.SessionOptions()
            sess_options.log_severity_level = 3  # Error only
            self.model = onnxruntime.InferenceSession(self.weights, sess_options)
            self.input_name = self.model.get_inputs()[0].name
            self.label_name = self.model.get_outputs()[0].name
        elif self.backend == 'pytorch':
             # Fallback/Original logic for pytorch
             # Assuming standard architecture params from original script defaults
             # You might need to make these configurable if using PyTorch backend extensively
             ndim = 64
             embed_dim = 256
             self.model = ResNet101(feat_dim=ndim, embed_dim=embed_dim)
             self.model = self.model.to(self.device)
             checkpoint = torch.load(self.weights, map_location=self.device)
             self.model.load_state_dict(checkpoint['state_dict'], strict=False)
             self.model.eval()

    def process_file(self, wav_path, lab_path, ark_file, seg_file, seg_len=144, seg_jump=24):
        """
        Process a single audio file to extract x-vectors.
        writes to opened ark_file and seg_file handles.
        """
        import kaldi_io # Lazy import to avoid circular dependency issues if any, or just standard import
        
        fn = os.path.splitext(os.path.basename(wav_path))[0]
        
        signal, samplerate = sf.read(wav_path)
        # Load VAD labels
        # lab file is expected to be [start end] in seconds
        if not os.path.exists(lab_path):
            print(f"Warning: Lab file not found {lab_path}")
            return

        labs = np.atleast_2d((np.loadtxt(lab_path, usecols=(0, 1)) * samplerate).astype(int))
        
        if samplerate == 8000:
            noverlap = 120
            winlen = 200
            window = features.povey_window(winlen)
            fbank_mx = features.mel_fbank_mx(
                winlen, samplerate, NUMCHANS=64, LOFREQ=20.0, HIFREQ=3700, htk_bug=False)
        elif samplerate == 16000:
            noverlap = 240
            winlen = 400
            window = features.povey_window(winlen)
            fbank_mx = features.mel_fbank_mx(
                winlen, samplerate, NUMCHANS=64, LOFREQ=20.0, HIFREQ=7600, htk_bug=False)
        else:
            raise ValueError(f'Only 8kHz and 16kHz are supported. Got {samplerate} instead.')

        LC = 150
        RC = 149

        np.random.seed(3) 
        signal = features.add_dither((signal*2**15).astype(int))

        for segnum in range(len(labs)):
            seg = signal[labs[segnum, 0]:labs[segnum, 1]]
            if seg.shape[0] > 0.01*samplerate:
                seg = np.r_[seg[noverlap // 2 - 1::-1],
                            seg, seg[-1:-winlen // 2 - 1:-1]]
                fea = features.fbank_htk(seg, window, noverlap, fbank_mx,
                                         USEPOWER=True, ZMEANSOURCE=True)
                fea = features.cmvn_floating_kaldi(fea, LC, RC, norm_vars=False).astype(np.float32)

                slen = len(fea)
                start = -seg_jump

                for start in range(0, slen - seg_len, seg_jump):
                    data = fea[start:start + seg_len]
                    xvector = get_embedding(
                        data, self.model, label_name=self.label_name, input_name=self.input_name, backend=self.backend, device=self.device)

                    key = f'{fn}_{segnum:04}-{start:08}-{(start + seg_len):08}'
                    if np.isnan(xvector).any():
                        logger.warning(f'NaN found, not processing: {key}')
                    else:
                        seg_start = round(labs[segnum, 0] / float(samplerate) + start / 100.0, 3)
                        seg_end = round(labs[segnum, 0] / float(samplerate) + start / 100.0 + seg_len / 100.0, 3)
                        seg_file.write(f'{key} {fn} {seg_start} {seg_end}{os.linesep}')
                        latin1_key = key.encode('latin1', 'ignore').decode('latin1')
                        kaldi_io.write_vec_flt(ark_file, xvector, key=latin1_key)

                if slen - start - seg_jump >= 10:
                    data = fea[start + seg_jump:slen]
                    xvector = get_embedding(
                        data, self.model, label_name=self.label_name, input_name=self.input_name, backend=self.backend, device=self.device)

                    key = f'{fn}_{segnum:04}-{(start + seg_jump):08}-{slen:08}'

                    if np.isnan(xvector).any():
                        logger.warning(f'NaN found, not processing: {key}')
                    else:
                        seg_start = round(
                            labs[segnum, 0] / float(samplerate) + (start + seg_jump) / 100.0, 3
                        )
                        seg_end = round(labs[segnum, 1] / float(samplerate), 3)
                        seg_file.write(f'{key} {fn} {seg_start} {seg_end}{os.linesep}')
                        latin1_key = key.encode('latin1', 'ignore').decode('latin1')
                        kaldi_io.write_vec_flt(ark_file, xvector, key=latin1_key)

    def process_directory(self, wav_dir, lab_dir, out_ark_fn, out_seg_fn, file_list=None):
        """
        Batch process files.
        """
        import kaldi_io

        if file_list is None:
            # Default to all wavs in wav_dir
            file_list = [os.path.splitext(f)[0] for f in os.listdir(wav_dir) if f.endswith('.wav')]
        
        with open(out_seg_fn, 'w') as seg_file:
            with open(out_ark_fn, 'wb') as ark_file:
                 for fn in file_list:
                     wav_path = os.path.join(wav_dir, fn + ".wav")
                     lab_path = os.path.join(lab_dir, fn + ".lab")
                     if os.path.exists(wav_path):
                         self.process_file(wav_path, lab_path, ark_file, seg_file)
                     else:
                         print(f"File not found: {wav_path}")
