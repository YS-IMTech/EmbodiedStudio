<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/img/brand/wordmark-dark.png">
    <img src="docs/assets/img/brand/wordmark-light.png" width="420" alt="Embodied Studio">
  </picture>
</p>

<h3 align="center">Benchmarking Robot-Use Agents with Agent-Driven Task Generation</h3>

<p align="center">
  <a href="https://ys-imtech.github.io/">Shuai&nbsp;Yang</a>, <a href="https://stevewongv.github.io/">Tianyu&nbsp;Wang</a>, <a href="https://gujiuxiang.com">Jiuxiang&nbsp;Gu</a>, <a href="https://www.shaotengliu.com/">Shaoteng&nbsp;Liu</a>, <a href="https://hwjiang1510.github.io">Hanwen&nbsp;Jiang</a>, <a href="https://haodong2000.github.io/">Haodong&nbsp;Li</a>, <a href="https://xyliugo.github.io/">Xiangyan&nbsp;Liu</a>, <a href="https://wutong16.github.io/">Tong&nbsp;Wu</a>, <a href="https://chongjiange.github.io/">Chongjian&nbsp;Ge</a><sup>†</sup><br>
  <b>Adobe&nbsp;Research, Stanford&nbsp;University</b><br>
  <sup>†</sup>Corresponding Author
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.33569"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B" alt="Paper"></a>
  <a href="https://ys-imtech.github.io/projects/EmbodiedStudio/"><img src="https://img.shields.io/badge/Project-Page-2EA44F" alt="Project Page"></a>
  <a href="https://youtu.be/AKK5g35z9WU"><img src="https://img.shields.io/badge/Demo-YouTube-FF0000?logo=youtube&amp;logoColor=white" alt="Demo Video"></a>
  <a href="https://huggingface.co/datasets/ysmikey/RoboCha-40"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Benchmark-RoboCha--40-FFD21E" alt="RoboCha-40"></a>
  <a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/"><img src="https://img.shields.io/badge/Documentation-Embodied%20Studio-0A66C2" alt="Documentation"></a>
  <img src="https://visitor-badge.laobi.icu/badge?page_id=YS-IMTech.EmbodiedStudio" alt="Visitors">
</p>

<p align="center">
  <a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/gui.html#tutorial-video"><img src="assets/teaser.webp" width="840" alt="Recorded evaluation episodes of 24 RoboCha-40 tasks on a wall; eight come forward in turn and play their highlights, starting with R02, the sliding number puzzle. Select to watch the GUI tutorial video."></a>
</p>

## Embodied Studio

Embodied Studio takes a robot task from a short specification to an evaluated MLLM policy. An authoring agent builds the task in the simulator and two independent critics review it; you save it as a version, edit it in plain language and evaluate any connected MLLM on it. Studio runs on one Linux GPU host, in the browser or from the command line, and RoboCha-40 was built with it.

- **Specify**: describe the scene, the robots, the goal and the rules in one `task.yaml`, with reference images.
- **Authoring agent**: builds the scene, the rules and the scoring, and checks them in the simulator.
- **Independent critics**: two critics review appearance, behavior and scoring; the agent repairs what they find.
- **Versioned task packages**: each saved version is a Runtime and a Full package; every edit becomes a new version and the saved one stays as it is.
- **Evaluation**: run any connected MLLM as the policy on one task or a RoboCha-40 batch, and watch its cameras live.
- **Results**: a rubric-based score with its metrics, episode playback from every camera, and each model call with its usage.
- **GUI and CLI**: Studio in the browser and the command line call the same services and write the same records.

## Documentation

<table>
  <thead>
    <tr><th>Category</th><th>Section</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr><td rowspan="3"><b>Start</b></td><td><a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/">Overview</a></td><td>What Studio does, from a task specification to an evaluated policy</td></tr>
    <tr><td><a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/get-started.html">Get&nbsp;Started</a></td><td>A first run: install, connect a model, then build and evaluate R02</td></tr>
    <tr><td><a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/installation.html">Installation</a></td><td>Set up Studio, the simulator and RoboCha-40, then connect models</td></tr>
    <tr><td rowspan="7"><b>Workflow</b></td><td><a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/workflow/">Six&nbsp;Steps</a></td><td>How the six steps fit together, from specification to results</td></tr>
    <tr><td><a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/workflow/specify.html">Step&nbsp;0&nbsp;·&nbsp;Specify</a></td><td>Write the task as one <code>task.yaml</code> with reference images</td></tr>
    <tr><td><a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/workflow/build.html">Step&nbsp;1&nbsp;·&nbsp;Build</a></td><td>The authoring agent builds the task and two critics review it</td></tr>
    <tr><td><a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/workflow/review.html">Step&nbsp;2&nbsp;·&nbsp;Review&nbsp;&amp;&nbsp;Save</a></td><td>Check the task, its scoring and the critic reports, then save a version</td></tr>
    <tr><td><a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/workflow/edit.html">Step&nbsp;3&nbsp;·&nbsp;Edit</a></td><td>Change a saved task in plain language and keep it as a new version</td></tr>
    <tr><td><a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/workflow/evaluate.html">Step&nbsp;4&nbsp;·&nbsp;Evaluate</a></td><td>Run an MLLM policy on a saved task and watch it live</td></tr>
    <tr><td><a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/workflow/results.html">Step&nbsp;5&nbsp;·&nbsp;Results</a></td><td>Read the score, replay every camera and inspect each model call</td></tr>
    <tr><td><b>Benchmark</b></td><td><a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/robocha-40.html">RoboCha-40</a></td><td>The 40 tasks, how to install them and how to evaluate a model on them</td></tr>
    <tr><td rowspan="2"><b>Guides</b></td><td><a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/gui.html">GUI&nbsp;Guide</a></td><td>Use Studio in the browser, with the tutorial video</td></tr>
    <tr><td><a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/cli.html">CLI&nbsp;Reference</a></td><td>Run Studio's workflow from the terminal</td></tr>
    <tr><td rowspan="2"><b>Reference</b></td><td><a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/reference/packages.html">Task&nbsp;Packages</a></td><td>What a saved task contains and how its packages and versions work</td></tr>
    <tr><td><a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/reference/outputs.html">Outputs</a></td><td>Where evaluations, builds and Studio keep their files, and what each record means</td></tr>
  </tbody>
</table>

## RoboCha-40 Benchmark

<p align="center">
  <a href="https://ys-imtech.github.io/projects/EmbodiedStudio/docs/robocha-40.html"><img src="docs/assets/img/readme/robocha-40.webp" width="840" alt="The 40 RoboCha-40 tasks in four rows: reasoning, dynamic manipulation, precision and cooperation, each with its robots."></a>
</p>

- **40 tasks in four capability dimensions**, ten in each:
  - **R · Reasoning**: infer hidden state, spatial relations and physical consequences.
  - **D · Dynamic manipulation**: predict motion and time actions on moving objects.
  - **P · Precision**: accurate alignment, controlled contact and stability.
  - **C · Cooperation**: coordinate interdependent actions across two robots.
- **Three difficulty levels**: 6 tasks at L1, 17 at L2 and 17 at L3.
- **Robots**: reasoning, dynamic manipulation and precision tasks use one dual-arm ARX X5; cooperation tasks use two robots: two R1 Pro mobile manipulators, two dual-arm ARX X5 or one of each.
- **Rubric-based scores**: every task has a score from 0 to 100.
- **Built with Embodied Studio**: each task ships as a Runtime package and as a Full package that adds its editable build project.

### Leaderboard

<p align="center">
  <img src="docs/assets/img/readme/leaderboard.webp" width="840" alt="RoboCha-40 leaderboard of eleven MLLMs, as success rate and mean task score: 1. GPT-6.3 Astra 55.0%, 69.6; 2. Claude Opus 5.6 52.5%, 69.9; 3. Claude Fable 5.2 40.0%, 52.3; 4. GPT-6.2 Astra 37.5%, 53.8; 5. Gemini 4 Neon 35.0%, 47.4; 6. GPT-6.2 Sol 27.5%, 40.5; 7. GPT-6 Astra 20.0%, 34.9; 8. Claude Opus 5.5 12.5%, 23.2; 9. GPT-6.1 Terra 10.0%, 28.9; 10. Kimi K3.1 0.0%, 5.0; 11. Grok 4.7 0.0%, 3.7.">
</p>

## Citation

```bibtex
@article{yang2026embodiedstudio,
  title={Embodied Studio: Benchmarking Robot-Use Agents with Agent-Driven Task Generation},
  author={Yang, Shuai and Wang, Tianyu and Gu, Jiuxiang and Liu, Shaoteng and Jiang, Hanwen and Li, Haodong and Liu, Xiangyan and Wu, Tong and Ge, Chongjian},
  journal={arXiv preprint arXiv:2612.33569},
  year={2026}
}
```

## Acknowledgments

We thank the authors of [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo), [RoboProbe](https://github.com/RoboProbe/RoboProbe), [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab), [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and [cuRobo](https://github.com/NVlabs/curobo) for their open-source work.
