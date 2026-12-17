<!--
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this project except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. -->

[English](./README.md) | [中文](./README_zh.md)

<p align="center">
    <img src="assets/xllm_service_title.png" alt="xLLM" style="width:50%; height:auto;">
</p>


## 1. Project Overview
**xLLM-service** is a service-layer framework developed based on the **xLLM** inference engine, providing efficient, fault-tolerant, and flexible LLM inference services for clustered deployment.

xLLM-service targets to address key challenges in enterprise-level service scenarios:

- How to ensure the SLA of online services and improve resource utilization of offline tasks in a hybrid online-offline deployment environment.

- How to react to changing request loads in actual businesses, such as fluctuations in input/output lengths.

- Resolving performance bottlenecks of multimodal model requests.

- Ensuring high reliability of computing instances.

---

## 2. Key Features
With management of computing resource pools, intelligent scheduling and preemption of hybrid requests, and real-time monitoring of computing instances, xLLM-service achieves the following key features:

- Unified scheduling of online and offline requests, with preemptive execution for online requests and best-effort execution for offline requests.

- Adaptive dynamic allocation of PD ratios, supporting efficient switching of instance PD roles.

- EPD three-stage disaggregation for multimodal requests, with intelligent resource allocation for different stages.

- Fault-tolerant architecture, fast detection of instance error and automatic rescheduling for interrupted requests. 

---

## 3. Core Architecture

```
xllm-service/
└── xllm_service/
    ├── chat_template/
    ├── common/
    ├── http_service/
    ├── rpc_service/
    ├── tokenizer/
    └── master.cpp
```

---


## 4. Quick Start

Build a standalone wheel from the full xLLM checkout in a Linux development environment.

```bash
git clone https://github.com/xLLM-AI/xllm.git
cd xllm/xllm-service
python setup.py bdist_wheel
python -m pip install dist/xllm_service-*.whl
```

The installed `xllm-service` command takes the same arguments as `xllm_master_serving`. You can also build the executable directly with CMake.

```bash
cmake -S . -B build
cmake --build build --target xllm_master_serving --parallel 8
```

For deployment and configuration, see the [xLLM Service guide](https://docs.xllm-ai.com/en/xllm_service/getting_started/).

---

## 5. Community & Support

If you encounter any issues along the way, you are welcomed to submit reproducible steps and log snippets in the project's Issues area, or contact the xLLM Core team directly via your internal Slack.

---

## 6. License

[Apache License](../LICENSE)
