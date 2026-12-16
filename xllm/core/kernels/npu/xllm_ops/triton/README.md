# Triton NPU operators

Each subdirectory is one Python/Triton operator:

```
<op>/
  solution.py   prepare / prepared.run / run
  DESIGN.md     interface, algorithm, validation, stream and lifetime, memory
  README.md     dependencies and how to run the tests
  tests/        pytest coverage on the target device
```

These operators run through Triton and are imported from Python. They are not part
of the `xllm_ops` C++ library: `../CMakeLists.txt` lists its sources explicitly, so
nothing in this directory is compiled into the aclnn package. Ascend C / aclnn
operators belong in the parent directory instead.

Tests run on the target device with the operator directory on `PYTHONPATH`:

```bash
cd <op> && PYTHONPATH=. python -m pytest tests -q
```
