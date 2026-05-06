import logging
import sys
from os import path as osp
from pathlib import Path
from time import time

import torch

from neosr.data import build_dataloader, build_dataset
from neosr.models import build_model
from neosr.utils import get_root_logger, get_time_str, make_exp_dirs, tc
from neosr.utils.options import parse_options


def _estimate_initial_batch_size(opt: dict, dataset_opt: dict) -> int:
    requested = int(
        dataset_opt.get(
            "batch_size",
            opt.get("val", {}).get("batch_size", 1),
        )
        or 1
    )
    min_batch = int(opt.get("val", {}).get("min_batch_size", 1) or 1)
    max_batch = int(opt.get("val", {}).get("max_batch_size", requested) or requested)
    requested = max(min_batch, min(requested, max_batch))
    if not opt.get("val", {}).get("adaptive_batching", False):
        return requested
    if not torch.cuda.is_available():
        return min_batch
    try:
        free_bytes, _ = torch.cuda.mem_get_info()
    except Exception:
        return requested
    free_gib = free_bytes / float(1024**3)
    if free_gib >= 20:
        aggressive = min(max_batch, max(requested, 8))
    elif free_gib >= 12:
        aggressive = min(max_batch, max(requested, 6))
    elif free_gib >= 8:
        aggressive = min(max_batch, max(requested, 4))
    elif free_gib >= 4:
        aggressive = min(max_batch, max(requested, 2))
    else:
        aggressive = min_batch
    return max(min_batch, aggressive)


def test_pipeline(root_path: str) -> None:
    # parse options, set distributed setting, set ramdom seed
    opt, _ = parse_options(root_path, is_train=False)

    if torch.cuda.is_available():
        torch.set_default_device("cuda")
        torch.backends.cudnn.benchmark = True

    # mkdir and initialize loggers
    make_exp_dirs(opt)
    log_file = Path(opt["path"]["log"]) / f"test_{opt['name']}_{get_time_str()}.log"
    logger = get_root_logger(
        logger_name="neosr", log_level=logging.INFO, log_file=str(log_file)
    )

    # create test dataset and dataloader
    test_loaders = []
    for _, dataset_opt in sorted(opt["datasets"].items()):
        dataset_opt["batch_size"] = _estimate_initial_batch_size(opt, dataset_opt)
        dataset_opt["num_worker_per_gpu"] = int(
            dataset_opt.get(
                "num_worker_per_gpu",
                opt.get("val", {}).get("num_workers", 0),
            )
            or 0
        )
        dataset_opt["persistent_workers"] = bool(
            dataset_opt["num_worker_per_gpu"] > 0
            and dataset_opt.get("persistent_workers", False)
        )
        opt.setdefault("val", {})["batch_size"] = dataset_opt["batch_size"]
        opt["val"]["num_workers"] = dataset_opt["num_worker_per_gpu"]
        test_set = build_dataset(dataset_opt)
        num_gpu = opt.get("num_gpu", "auto")
        test_loader = build_dataloader(
            test_set,  # type: ignore[reportArgumentType]
            dataset_opt,
            num_gpu=num_gpu,
            dist=opt["dist"],
            sampler=None,
            seed=opt["manual_seed"],
        )
        logger.info(f"Number of test images in {dataset_opt['name']}: {len(test_set)}")  # type: ignore[reportArgumentType]
        logger.info(
            "Adaptive batch size: %s (min=%s, max=%s, workers=%s, tile=%s)",
            dataset_opt["batch_size"],
            opt.get("val", {}).get("min_batch_size", 1),
            opt.get("val", {}).get("max_batch_size", dataset_opt["batch_size"]),
            dataset_opt["num_worker_per_gpu"],
            opt.get("val", {}).get("tile", -1),
        )
        test_loaders.append(test_loader)

    # create model
    model = build_model(opt)

    try:
        for test_loader in test_loaders:
            test_set_name = test_loader.dataset.opt["name"]  # type: ignore[attr-defined]
            logger.info(f"Testing {test_set_name}...")
            start_time = time()
            model.validation(  # type: ignore[reportAttributeAccessIssue,attr-defined]
                test_loader,
                current_iter=opt["name"],
                tb_logger=None,
                save_img=opt["val"].get("save_img", True),
            )
            end_time = time()
            total_time = end_time - start_time
            n_img = len(test_loader.dataset)  # type: ignore[arg-type]
            fps = n_img / total_time
            logger.info(
                f"{tc.light_green}Inference took {total_time:.2f} seconds, at {fps:.2f} fps.{tc.end}"
            )
    except KeyboardInterrupt:
        logger.info(f"{tc.red}Interrupted.{tc.end}")
        sys.exit(0)


if __name__ == "__main__":
    root_path = Path.resolve(Path(__file__) / osp.pardir)
    test_pipeline(str(root_path))
