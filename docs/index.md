---
layout: default
title: "HF Hot"
---

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]

## Updated on 2026.12.28
> Usage instructions: [here]({{ site.baseurl }}/README.html#usage)

<style>.paper-nav{display:flex;flex-wrap:wrap;gap:.45rem;margin:1rem 0 1.25rem 0}.paper-nav a{border:1px solid #d0d7de;border-radius:999px;padding:.32rem .7rem;text-decoration:none;color:#24292f;background:#fff;font-size:.92rem}.paper-nav a.active{background:#0969da;color:#fff;border-color:#0969da}</style>

<nav class="paper-nav"><a href="{{ site.baseurl }}/" class="active">HF Hot</a>
<a href="{{ site.baseurl }}/conferences/corl-2026.html">CoRL 2026</a>
<a href="{{ site.baseurl }}/conferences/rss-2026.html">RSS 2026</a>
<a href="{{ site.baseurl }}/conferences/cvpr-2026.html">CVPR 2026</a>
<a href="{{ site.baseurl }}/conferences/corl-2025.html">CoRL 2025</a>
<a href="{{ site.baseurl }}/conferences/neurips-2025.html">NeurIPS 2025</a>
<a href="{{ site.baseurl }}/dexterous.html">Dexterous</a>
<a href="{{ site.baseurl }}/manipulation.html">Manipulation</a>
<a href="{{ site.baseurl }}/vla.html">VLA</a>
<a href="{{ site.baseurl }}/tactile.html">Tactile</a>
<a href="{{ site.baseurl }}/sim2real.html">Sim2Real</a></nav>

## 🔥 HuggingFace Hot Papers

| Publish Date | Title & Abstract | Authors | Links |
|:---------|:-----------------------|:---------|:------|
| **2026-12-24** | **Motion World Models for Robot Control** `Manipulation` 🔥 HF#6 💻 Code<br>We introduce Motion World Models (MWMs), a framework for language-conditioned robot control that jointly predicts future RGB frames, dense pixel motion, and relative depth with RGB-only visual conditioning. MWMs adapt a pretrained image-text-to-video diffusion model into a Motion Dreamer. Given the current RGB observation and a language instruction, the Motion Dreamer predicts a video using view... | Michael S. Ryoo Team | [ArXiv](http://arxiv.org/abs/2612.41448) / [Code](https://github.com/LostXine/MWMs) / [HF](https://huggingface.co/papers/2612.41448) |
| **2026-12-22** | **Speak, Plan, Switch: A Benchmark and Interactive Agent Harness for Acting on Evolving User Intent** `VLA` 🔥 HF#14<br>When users speak to revise ongoing tasks, robots must plan from the state left by prior actions and switch tasks without resetting the environment. Existing vision-language-action (VLA) task-switching methods typically lack spoken interaction, while audio-conditioned robotic systems remain limited in accounting for interaction history and physical constraints. We introduce Talk2Switch, a... | Yansong Tang Team | [ArXiv](http://arxiv.org/abs/2612.37610) / [Web](https://geyi-fan.github.io/Talk2Switch/) / [HF](https://huggingface.co/papers/2612.37610) |
| **2026-12-24** | **Obs2Act: Co-Evolving Reusable Tools and Task Experience from Structured Execution Feedback** `Dexterous` `Tactile` 🔥 HF#19<br>Reusing execution experience is valuable in embodied manipulation because it lets agents improve across episodes without exploring from scratch. However, existing agentic methods mostly summarize past trajectories as text while keeping sensing and control primitives fixed, leaving agents unable to compute 3D geometry or contact criteria across vision, tactile, and force feedback. In long-horizon... | Zhineng Chen Team | [ArXiv](http://arxiv.org/abs/2612.40783) / [HF](https://huggingface.co/papers/2612.40783) |
| **2026-12-24** | **PhysBarrier-WM: Division-Free Polytope Control Barriers, Stateless Antithetic Dithering, and Structure-Preserving Online World Models** `Dexterous` `Manipulation` 🔥 HF#21<br>GPU-parallel controllers for contact-rich manipulation face three coupled failure modes. Planners exploit deterministic 4-bit quantization staircases to hallucinate reward. QP filters stall under divisions and warp divergence. Meanwhile, fixed-model barrier shields lock up when contact wrenches shift.   We present PhysBarrier-WM, a three-layer control and safety-shield architecture. Stateless... | Lngel Kyo | [ArXiv](http://arxiv.org/abs/2612.41052) / [HF](https://huggingface.co/papers/2612.41052) |
| **2026-12-24** | **From Policies to Systems: Characterizing and Optimizing Embodied AI Execution with EmbodiedPerf** `Dexterous` 🔥 HF#35 💻 Code<br>Embodied AI policies are increasingly capable, but their growing computational demands strain robots' limited onboard compute and energy budgets. Improving efficiency requires a systematic understanding of execution costs and bottlenecks. Yet existing evaluations (1) lack comparable measurement, (2) overlook co-execution interference between high-level policies and low-level control, and (3)... | Zishen Wan Team | [ArXiv](http://arxiv.org/abs/2612.40954) / [Code](https://github.com/wan-research-group/EmbodiedPerf) / [HF](https://huggingface.co/papers/2612.40954) |
| **2026-12-24** | **WEDex: Can Frontier Models Control Two Dexterous Hands in the Real World?** `Dexterous` `HF-Hot` 🔥 HF#40 💻 Code<br>We present WEDex, a real-world benchmark in which frontier models control a bimanual robot with two five-fingered hands. Every model uses the same harness: at each decision it sees three camera images and a text state report and answers with tool calls that locate points, move the arms and shape the hands. We evaluate seven models, each at its provider's high reasoning setting, on 33 tasks in... | Yue Wang Team | [ArXiv](http://arxiv.org/abs/2612.40532) / [Code](https://github.com/worldEngineDev/WEDex-Harness) / [HF](https://huggingface.co/papers/2612.40532) |
| **2026-12-23** | **DreamTamer: From Lucky Samples to Reliable Futures in Action Conditioned World Models** `HF-Hot` 🔥 HF#43<br>Action-conditioned world models (ACWMs) predict future observations from past frames and robot actions, and are increasingly used in place of real-world interaction for policy learning, planning, and evaluation. In these settings, a prediction is useful only if it faithfully reflects the consequences of the given actions. We observe that pretrained ACWMs frequently violate this requirement: under... | Zhipeng Zhang Team | [ArXiv](http://arxiv.org/abs/2612.39173) / [Web](https://robbyant-research.github.io/DreamTamer-projpage/) / [HF](https://huggingface.co/papers/2612.39173) |
| **2026-12-24** | **WAM Beats VLA on Most Tasks in a Controlled Comparison** `VLA` 🔥 HF#47 💻 Code<br>Comparisons between vision-language-action models (VLAs) and world action models (WAMs) usually conflate differences in pretrained backbones, action experts, and training data. We present a controlled comparison built on two pretrained backbones of comparable scale: Qwen3-VL-8B, and Wan2.2-TI2V-5B with its frozen 5.7B UMT5-XXL text encoder. We pair each backbone with an independently trained... | Weihao Yu Team | [ArXiv](http://arxiv.org/abs/2612.41454) / [Code](https://github.com/iPPLab/WAM-vs-VLA) / [HF](https://huggingface.co/papers/2612.41454) |
| **2026-12-24** | **Nesterov Policy Optimization** `HF-Hot` 🔥 HF#50 💻 Code<br>Reinforcement learning (RL) with verifiable rewards substantially improves the reasoning ability of large language models (LLMs), yet realistic off-policy training, characterized by asynchronous rollouts, policy staleness, and training-inference mismatch, exposes a sharp trade-off between advancing task-specific capability and preserving general capability (measured by perplexity on general... | Furu Wei Team | [ArXiv](http://arxiv.org/abs/2612.41057) / [Code](https://github.com/callsys/NPO) / [HF](https://huggingface.co/papers/2612.41057) |

[contributors-shield]: https://img.shields.io/github/contributors/cold-young/robotics_paper_daily.svg?style=for-the-badge
[contributors-url]: https://github.com/cold-young/robotics_paper_daily/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/cold-young/robotics_paper_daily.svg?style=for-the-badge
[forks-url]: https://github.com/cold-young/robotics_paper_daily/network/members
[stars-shield]: https://img.shields.io/github/stars/cold-young/robotics_paper_daily.svg?style=for-the-badge
[stars-url]: https://github.com/cold-young/robotics_paper_daily/stargazers
[issues-shield]: https://img.shields.io/github/issues/cold-young/robotics_paper_daily.svg?style=for-the-badge
[issues-url]: https://github.com/cold-young/robotics_paper_daily/issues