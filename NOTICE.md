# Software and data attribution

The original Cross codec is distributed under the [MIT license](LICENSE). The release keeps the copyright statement from the source project.

[StateQuant](https://github.com/HallerPatrick/StateQuant) is included under its own [Apache 2.0 license](third_party/StateQuant/LICENSE). Its [citation file](third_party/StateQuant/CITATION.cff) is preserved. PACE is described by [Haller, Laitenberger and Akbik](https://arxiv.org/abs/2610.29545).

The DASC-NR comparison adapts head selection and no-replay restoration from [DASC](https://arxiv.org/abs/2608.30386) to the PACE-4 base. DSQ-2 adapts decoupled scaling from [Q-Mamba](https://aclanthology.org/2025.findings-acl.551/). These study implementations are local adaptations. The optional ZFP comparison uses an external installation of [ZFP](https://github.com/LLNL/zfp).

Question IDs refer to OpenBookQA, CommonsenseQA, English LogiQA, ARC-Challenge and MMLU-Pro. See the [evaluation](experiments/breadth_sources.json) and [supporting](experiments/mc_source.json) manifests for their pinned sources. Model weights and original question texts must be obtained separately under the respective providers’ terms. The source license does not extend to third-party models, datasets or external dependencies.
