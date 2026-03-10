import os, json
import argparse
import datetime
from utils.training import ARCTrainer

from utils.cfg_util import merge_config_with_args
from utils.tcp_logging import start_logger, close_logger, shutdown_logger

from ray.train.torch import TorchTrainer
from ray.air.config import ScalingConfig


def main(config_path, name, stages, num_gpus=2, opt_args=None, log_host="127.0.0.1", log_port=12345):
    
    # Replace 'data_path' with the path to your JSON files
    with open(config_path, 'r') as f:
        parameters = json.load(f)

    parameters["STAGES"] = stages
    
    # Create output folders
    ts = str(datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))

    t_path = os.path.join(parameters["OUTPUT_PATH"], ts + ("_" if len(name) > 0 else "") + name)
    if 'TRAINING_PATH' in parameters.keys() and parameters['TRAINING_PATH'] != "":
        t_path = t_path + "--" + os.path.split(parameters['TRAINING_PATH'])[-1]
    os.makedirs(t_path, exist_ok=False)

    parameters['TRAINING_PATH'] = t_path
    parameters['LOGGING_HOST'] = log_host
    parameters['LOGGING_PORT'] = log_port

    # merge with arguments
    if opt_args: parameters = merge_config_with_args(parameters, opt_args)

    # Dump parameters
    with open(os.path.join(t_path, "training_settings.json"), "w") as outfile:
        json.dump(parameters, outfile, indent=4)
        
    print(parameters)

    ################################
    # Start ARC Training
    ################################

    t_start_fe = datetime.datetime.now()
    # Create folder structure
    os.makedirs(os.path.join(t_path, 'networks'), exist_ok=True)
    os.makedirs(os.path.join(t_path, 'images'), exist_ok=True)
    
    # start logger
    start_logger(log_host, log_port, t_path, num_gpus, "ray/")
    
    if num_gpus <= 1:
        ARCTrainer(parameters, num_gpus=num_gpus).run()
    else:
        trainer = TorchTrainer(
            train_loop_per_worker=lambda cfg: ARCTrainer(cfg, num_gpus=num_gpus).run(),
            train_loop_config=parameters,
            scaling_config=ScalingConfig(num_workers=num_gpus, use_gpu=True)
        )
        print(trainer.fit())

    # Save time
    t_end_fe = datetime.datetime.now()
    
    print(F"Trained arc. Took: {t_end_fe - t_start_fe}.", flush=True)

    # Close logger
    close_logger(log_host, log_port)
    

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Dataset generation script")
    ap.add_argument('-c', '--config_path', type=str, default="arc/configs/train.json", help="json file path simulation parameters")
    ap.add_argument('-n', '--name', type=str, default="", help="optional name of run")
    ap.add_argument('-s','--stages', nargs='+', default=["reconstruction", "task_inference"], help='list of stages')
    ap.add_argument('-gpus', '--num_gpus', type=int, default=2, help="number of GPUs to use")
    ap.add_argument('-lh', '--log_host', type=str, default="172.21.6.190", help="tcp ip adress of host pc for logging")
    ap.add_argument('-lp', '--log_port', type=int, default=12345, help="tcp port of host pc for logging")

    ap.add_argument(
        "opts",
        help="Modify config using the command-line",
        default=None,
        nargs=argparse.REMAINDER,
    )

    args = ap.parse_args()

    main(args.config_path, args.name, args.stages, args.num_gpus, args.opts, log_host=args.log_host, log_port=args.log_port)