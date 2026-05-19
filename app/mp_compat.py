"""mediapipe 0.10.x + protobuf 4.x 호환 패치.

main.py 에서 가장 먼저 임포트해야 한다.
protobuf 4.x Python 구현체에서 FieldDescriptor.label 이 _label 로
바뀌어 mediapipe solution_base.py 가 AttributeError 를 내는 문제를 수정한다.
"""
import os

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

from google.protobuf import descriptor as _descriptor  # noqa: E402

if not hasattr(_descriptor.FieldDescriptor, "label"):
    _descriptor.FieldDescriptor.label = property(lambda self: self._label)
