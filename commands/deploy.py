from mera_models.utils import deploy_with_mera_wrapper

def get_args():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out_dir",
        default="./deploy_yolov11m",
        type=str,
    )
    parser.add_argument(
        "--model_path",
        # default="./source_model_files/yolov11m.onnx",
        default="./source_model_quantized/model_qtz.mera",
        type=str,
    )
    parser.add_argument(
        "--build_cfg",
        default="{'scheduler_config': {'mode': 'Fast'}}",
        type=str,
    )
    parser.add_argument(
        "--device",
        default="sakura2",
        type=str.lower,
    )
    parser.add_argument(
        "--target",
        default="ip",
        type=str.lower,
    )
    parser.add_argument(
        "--host_arch",
        default="x86",
        type=str.lower,
    )

    return parser.parse_args()

def deploy(args):
    deployed_path = deploy_with_mera_wrapper(
        source_model_path=args.model_path,
        out_dir=args.out_dir,
        host_arch=args.host_arch,
        platform=args.device,
        target=args.target,
        build_cfg=args.build_cfg,
    )

    print(f"SUCCESS, saved at {deployed_path}")

def main():
    args = get_args()
    deploy(args)

if __name__ == "__main__":
    main()