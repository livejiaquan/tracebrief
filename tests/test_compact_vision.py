"""Compact decoding/grouping tests use synthetic arrays, never model weights."""
import json
import math
import os
from pathlib import Path
import runpy
import sys

import pytest
from conftest import make_video, needs_ffmpeg
from tracebrief import compact_vision as compact
from tracebrief.vision import IncompleteVideoError


def test_the_compact_worker_rejects_a_decode_without_any_frames(tmp_path, monkeypatch):
    worker = Path(__file__).resolve().parents[1] / "scripts" / "vision_worker.py"
    request, output = tmp_path / "request.json", tmp_path / "output.json"
    request.write_text(json.dumps({"path": "clip.mp4", "settings": {"backend": "compact-onnx"}}))
    monkeypatch.setattr(sys, "argv", [str(worker), str(request), str(output)])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(compact, "analyze_video", lambda *args: {"timing": {"sampled_frames": 0}})
    with pytest.raises(IncompleteVideoError, match="No video frames"):
        runpy.run_path(str(worker))
    assert not output.exists()


def test_preprocess_preserves_bgr_scale_and_top_left_padding():
    np=pytest.importorskip('numpy');pytest.importorskip('cv2')
    image=np.full((10,20,3),[10,20,30],dtype=np.uint8)
    tensor,ratio=compact.preprocess(image,32)
    assert tensor.shape==(1,3,32,32)
    assert ratio==1.6
    assert tensor[0,:,0,0].tolist()==[10,20,30]
    assert tensor[0,:,31,31].tolist()==[114,114,114]


def test_decode_multiplies_objectness_and_keeps_overlapping_different_classes():
    np=pytest.importorskip('numpy')
    raw=np.zeros((21,7),dtype=np.float32)
    raw[0]=[1,1,math.log(2),math.log(2),.8,.75,.1]
    raw[1]=[0,1,math.log(2),math.log(2),.9,.6,.1]
    raw[2]=[-1,1,math.log(2),math.log(2),.8,.1,.75]
    detections=compact.decode(raw,input_size=32,ratio=1,width=32,height=32,confidence=.55,nms_iou=.45)
    assert [d['class_name'] for d in detections]==['person','forklift']
    assert detections[0]['confidence']==.6
    assert detections[0]['bbox_xyxy']==[0.,0.,16.,16.]


def test_decode_rejects_nonfinite_and_padding_only_boxes():
    np=pytest.importorskip('numpy')
    raw=np.zeros((21,7),dtype=np.float32)
    raw[0]=[float('nan'),0,0,0,1,1,0]
    raw[15]=[0,0,0,0,1,1,0]  # bottom/right padding beyond a narrow original frame
    assert compact.decode(raw,32,1,4,4,.5,.45)==[]


def test_decode_requires_expected_grid_and_two_classes():
    np=pytest.importorskip('numpy')
    with pytest.raises(ValueError,match='shape'):
        compact.decode(np.zeros((1,8)),32,1,32,32,.5,.45)


def test_grouping_matches_gap_minimum_peak_and_video_bounds():
    def obs(t,gap,index):
        return {'frame_index':index,'time_s':t,'image_path':f'{index}.jpg',
                'proximity_pairs':[{'gap_person_height_ratio':gap}]}
    events=compact.group_candidates([obs(0,.2,0),obs(2,.1,60),obs(5,.01,150)],10,2.1,2)
    assert len(events)==1
    assert events[0]['id']=='candidate-001'
    assert events[0]['start_s']==0
    assert events[0]['end_s']==3
    assert events[0]['peak_s']==2
    assert [e['frame_index'] for e in events[0]['evidence']]==[0,60]


@pytest.mark.parametrize('setting,value',[('sample_fps',0),('sample_fps',float('nan')),('confidence',1),('gap_ratio',-1),('min_samples',0),('merge_gap_s',-1),('input_size',415)])
def test_invalid_settings_fail_before_loading_model(setting,value):
    with pytest.raises(ValueError):
        compact.analyze_video('absent.mp4',{setting:value})


def test_missing_model_has_actionable_error():
    with pytest.raises(FileNotFoundError,match='ONNX'):
        compact.analyze_video('absent.mp4',{'model_path':'/tmp/nonexistent-compact-detector.onnx'})


def test_frozen_model_hash_mismatch_fails_before_onnx_loading(tmp_path):
    path=tmp_path/'modified.onnx';path.write_bytes(b'not the frozen weights')
    with pytest.raises(ValueError,match='SHA256'):
        compact.analyze_video('absent.mp4',{'model_path':str(path),'model_sha256':'0'*64})


def test_pair_rule_and_defaults_are_shared_with_existing_vision():
    from tracebrief import vision
    for key in ['gap_ratio','merge_gap_s','min_samples','nms_iou']:
        assert compact.DEFAULTS[key]==vision.DEFAULTS[key]
    boxes=[{'class_name':'person','bbox_xyxy':[0,0,10,100],'confidence':.8},
           {'class_name':'forklift','bbox_xyxy':[40,0,100,100],'confidence':.9}]
    assert compact._pairs(boxes,.3)==vision._pairs(boxes,.3)
    assert compact._pairs(boxes,.3)[0]['gap_person_height_ratio']==.3


@needs_ffmpeg
@pytest.mark.parametrize('mode,video_options,short',[
    ('upload',{},True),
    ('scan',{},True),
    ('upload',{'drop_after':30},False),
    ('upload',{'offset':2.0},False),
    ('upload',{'drop_after':30},True),
    ('upload',{'offset':2.0},True),
],ids=['short-upload','short-scan','variable-frame-rate','leading-offset','short-variable-frame-rate','short-leading-offset'])
def test_cpu_detection_accepts_readable_frames_when_the_duration_is_uncertain(tmp_path, monkeypatch, mode, video_options, short):
    pytest.importorskip('cv2')
    pytest.importorskip('numpy')
    from tracebrief import scan, server

    (tmp_path/'onnxruntime.py').write_text(
        'import numpy as np\n'
        'from types import SimpleNamespace\n'
        'class SessionOptions: pass\n'
        'class InferenceSession:\n'
        '    def __init__(self, *args, **kwargs): pass\n'
        '    def get_inputs(self): return [SimpleNamespace(shape=[1, 3, 32, 32], name="input")]\n'
        '    def run(self, *args): return [np.zeros((21, 7))]\n',
        encoding='utf-8',
    )
    model=tmp_path/'model.onnx';model.write_bytes(b'fixture')
    video=make_video(tmp_path/'clip.mkv',[40]*(200 if short else 60),**video_options)
    if short:
        data=video.read_bytes()
        video.write_bytes(data[:len(data)//2])
    monkeypatch.setenv('PYTHONPATH',os.pathsep.join(filter(None,(str(tmp_path),os.getenv('PYTHONPATH')))))
    monkeypatch.setenv('TRACEBRIEF_VISION_PYTHON',sys.executable)
    monkeypatch.setenv('TRACEBRIEF_BACKEND','cpu')
    monkeypatch.setattr(server,'RUNTIME',tmp_path/'runtime')
    job_id='0123456789abcdef'
    job_path=server.job_path(job_id)
    server.write_json(job_path,{'id':job_id,'status':'queued'})
    settings={'backend':'compact-onnx','model_path':str(model),'input_size':32}

    if mode=='scan':
        site={'sample_fps':1.0,'decode':'all','hwaccel':'off','decode_threads':1}
        monkeypatch.setattr(scan,'JUST_DETECTED',{})
        raw=scan.detect(job_id,video,job_path.parent,settings,site,'Fixture',None)
        assert raw['timing']['sampled_frames']>0
        assert raw['sampling']['tail_warning'] in raw['warnings']
        return

    source={'name':'Fixture','source_label':'Synthetic fixture','video_url':'/media/clip.mkv'}
    server.process_job(job_id,video,source,settings)
    job=server.read_job(job_id)
    assert job['status']=='completed',job.get('error')
