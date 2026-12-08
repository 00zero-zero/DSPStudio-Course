# DSPStudio: structures, mappings and evaluation

The mathematical graph is the source of the reading order, not the import tree.
Read the domain structures first, then the operators, then their composition.
A frame is an RGB array; a video is an ordered stream with a uniform sampling grid.
The data model does not require materializing a four-dimensional video tensor.

## 1. Objects

`model.py` defines `SamplingAxis`, `VideoInfo`, and `Experiment`.
For fixed parameters, the transformation is:

```text
input video -> decoded uniform stream
  -> normalized samples -> noise -> spatial restoration -> spatial sampling
  -> temporal restoration -> temporal anti-aliasing and sampling
  -> additional amplitude quantization -> encoded output
```

Reference evaluation branches from the original and intermediate frames.
Reconstruction is used to align spatial grids for comparison, not to overwrite
the sampled output. Time-domain observations refer to retained frame indices.

## 2. Operators

| Module | Mapping |
|---|---|
| operators/amplitude.py | Normalize, quantize, convert to byte-valued samples |
| operators/noise.py | Signal degradation, seeded per frame |
| operators/denoise.py | Spatial restoration |
| operators/sampling.py | Filter design, axis filtering and decimation |
| operators/reconstruction.py | Spatial grid reconstruction |
| operators/temporal.py | Centered temporal window and stream transformation |
| operators/analysis.py | Luminance, Fourier analysis and reference metrics |
| operators/frame.py | Composition of the spatial mappings |

A filter stores coefficients and associated operations. A temporal operator
stores the live window because its mathematical input is a neighborhood rather
than an isolated frame. The same spatial mapping is used by the live preview
and formal experiment.

## 3. Experiment graph

```mermaid
flowchart TD
    M[model.Experiment] --> F[experiment.FrameMapping]
    I[video.uniform_frames] --> F
    F --> S[operators.frame.spatial_stages]
    S --> T[TemporalDecimator.transform: restore]
    T --> D[TemporalDecimator.transform: sample]
    D --> O[results.ResultWriter.emit]
    F --> O
    I --> O
    O --> R[Result files]
```

The edges from input and prepared frames to the writer carry observations and
reference data, not a second copy of the processing pipeline.
The direct temporal path bypasses unnecessary window evaluation.
`pipeline.process` owns the lifetime of the experiment and composes these
stages. `execution.ordered_map` owns the bounded ordered frame evaluation.
`results.ResultWriter` owns observation accumulation and output representation.

## 4. Evaluation

The optimized realization preserves polyphase decimation, separable filtering
and interpolation, real-valued FFT, cached coefficients and neural models,
ordered bounded parallelism, circular memory/disk windows, and retained-frame
fast paths. Storage and thread limits remain estimates, not a process-wide
hard memory limit.

## 5. Interface

`ui.window.Studio.build` exposes the component tree:

```text
Studio
  build_header
  build_controls
  build_workspace
    build_previews
    build_stats
    build_playback_controls
    build_analysis_tabs
```

The application is event-driven. Opening a source initializes the preview;
running an experiment snapshots the control values into an Experiment and
starts a Job. Completion loads the persisted result. Playback, Job and Task
in ui/workers.py are execution mechanisms, not additional DSP implementations.
The analysis tabs in ui/course.py reuse the domain mappings.

## 6. Entry points

```text
dspstudio -> cli.main
  gui     -> ui.window.launch -> Studio -> Job -> pipeline.process
  process -> pipeline.process
  compare / sweep -> experiments -> pipeline.process
  report  -> reporting.export -> word_report.export_word
```

Start with model.py and operators/frame.py, then read pipeline.py.
Expand a numerical operator or execution mechanism only when its internal
implementation is relevant.
