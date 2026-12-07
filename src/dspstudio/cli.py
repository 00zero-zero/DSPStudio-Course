"""Command line entry point. With no subcommand, launch the desktop laboratory."""
import argparse
import json
from pathlib import Path

from .core.config import DENOISERS, NOISES, SPATIAL_FILTERS, TEMPORAL_FILTERS, Experiment, RECONSTRUCTIONS, TIME_DENOISERS


def main():
    parser = argparse.ArgumentParser(prog="dspstudio", description="数字信号处理课程设计：视频实验台")
    parser._positionals.title = "命令"
    parser._optionals.title = "选项"
    commands = parser.add_subparsers(dest="command", title="实验命令")
    commands.add_parser("gui", help="启动中文桌面实验台")
    demo = commands.add_parser("demo", help="生成混叠演示视频")
    demo.add_argument("path", type=Path)
    demo.add_argument("--seconds", type=float, default=6)
    demo.add_argument("--rate", type=int, default=60)
    demo.add_argument("--width", type=int, default=480)
    demo.add_argument("--height", type=int, default=320)
    metadata = commands.add_parser("inspect", help="读取视频采集参数")
    metadata.add_argument("source")
    run = commands.add_parser("process", help="运行单项实验")
    run.add_argument("source")
    run.add_argument("destination")
    run.add_argument("--spatial", type=int, default=1)
    run.add_argument("--temporal", type=int, default=1)
    run.add_argument("--spatial-filter", choices=SPATIAL_FILTERS, default="Kaiser")
    run.add_argument("--temporal-filter", choices=TEMPORAL_FILTERS, default="Gaussian")
    run.add_argument("--noise", choices=NOISES, default="None")
    run.add_argument("--strength", type=float, default=0.08)
    run.add_argument("--denoiser", choices=DENOISERS, default="None")
    run.add_argument("--sigma", type=float, default=1.0)
    run.add_argument("--median-size", type=int, default=3)
    run.add_argument("--cutoff", type=float, default=0.15)
    run.add_argument("--periodic-fx", type=float, default=0.1875)
    run.add_argument("--periodic-fy", type=float, default=0.125)
    run.add_argument("--notch-width", type=float, default=0.012)
    run.add_argument("--memory-mib", type=int, default=256)
    run.add_argument("--seed", type=int, default=2026)
    run.add_argument("--model", default="")
    run.add_argument("--no-ssim", action="store_true")
    run.add_argument("--reconstruction",choices=RECONSTRUCTIONS,default="Linear")
    run.add_argument("--time-denoiser",choices=TIME_DENOISERS,default="None")
    run.add_argument("--time-window",type=int,default=5)
    run.add_argument("--bit-depth",type=int,default=8)
    run.add_argument("--auto-noise",action="store_true")
    sweep=commands.add_parser("sweep",help="按 JSON 参数网格执行对照实验")
    sweep.add_argument("source")
    sweep.add_argument("destination")
    sweep.add_argument("grid",type=Path)
    experiment = commands.add_parser("compare", help="运行九组对照实验")
    experiment.add_argument("source")
    experiment.add_argument("destination")
    alias = commands.add_parser("alias", help="测量正弦信号混叠抑制")
    alias.add_argument("directory")
    alias.add_argument("--factor", type=int, default=4)
    alias.add_argument("--rate", type=float, default=60)
    cube = commands.add_parser("spectrum3d", help="分析对齐的三维时空频谱")
    cube.add_argument("directory")
    cube.add_argument("--frames", type=int, default=128)
    cube.add_argument("--roi", type=int, default=96)
    cube.add_argument("--start", type=float, default=0)
    report = commands.add_parser("report", help="导出中文报告及图表")
    report.add_argument("directory")
    trainer = commands.add_parser("train", help="训练可选残差卷积网络")
    trainer.add_argument("source")
    trainer.add_argument("destination")
    trainer.add_argument("--epochs", type=int, default=5)
    trainer.add_argument("--patches", type=int, default=512)
    trainer.add_argument("--sigma", type=float, default=0.08)
    args = parser.parse_args()
    if args.command in (None, "gui"):
        from .ui.window import launch
        return launch()
    if args.command == "demo":
        from .demo import generate
        print(generate(args.path, args.seconds, args.rate, args.width, args.height))
    elif args.command == "inspect":
        from .media.video import inspect
        print(json.dumps(inspect(args.source).as_dict(), indent=2))
    elif args.command == "process":
        from .pipeline import process
        config = Experiment(spatial_factor=args.spatial, temporal_factor=args.temporal,
                            spatial_filter=args.spatial_filter, temporal_filter=args.temporal_filter,
                            noise=args.noise, strength=args.strength, denoiser=args.denoiser,
                            sigma=args.sigma, median_size=args.median_size, cutoff=args.cutoff,
                            periodic_fx=args.periodic_fx, periodic_fy=args.periodic_fy,
                            notch_width=args.notch_width, memory_mib=args.memory_mib, seed=args.seed,
                            model=args.model, compute_ssim=not args.no_ssim,
                            reconstruction=args.reconstruction,time_denoiser=args.time_denoiser,
                            time_window=args.time_window,bit_depth=args.bit_depth,auto_noise=args.auto_noise)
        print(json.dumps(process(args.source, args.destination, config), indent=2))
    elif args.command == "sweep":
        from .experiments import sweep
        sweep(args.source,args.destination,json.loads(args.grid.read_text(encoding="utf8")))
    elif args.command == "compare":
        from .experiments import compare
        compare(args.source, args.destination)
    elif args.command == "alias":
        from .aliasing import measure
        print(json.dumps(measure(args.directory, args.factor, args.rate), indent=2))
    elif args.command == "spectrum3d":
        from .spatiotemporal import analyze
        print(json.dumps(analyze(args.directory, args.frames, args.roi, args.start), indent=2))
    elif args.command == "report":
        from .reporting import export
        print(export(args.directory))
    elif args.command == "train":
        from .neural import train
        print(json.dumps(train(args.source, args.destination, args.epochs, args.patches, args.sigma),
                         indent=2))
