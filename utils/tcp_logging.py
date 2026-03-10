import os
import socket
import select
import numpy as np
import time
from multiprocessing import Process, Manager
import argparse

import pickle
from torch.utils.tensorboard import SummaryWriter

DT = np.dtype(np.int32)
DT = DT.newbyteorder('<')

SLEEP_TIME = 0.001

from sklearn.metrics import average_precision_score, precision_recall_curve

import matplotlib as mpl
mpl.use('Agg')  # No display
import matplotlib.pyplot as plt


class TCPLoggerServer:
    def __init__(self, host, port, epsilon=1e-8) -> None:

        self.host = host
        self.port = port
        
        self.pref = ""
        
        self.debug = False

        self.epsilon = epsilon
        
        self.weighted_acc = lambda x: weighted_acc(x, self.epsilon)
        self.precision = lambda x: precision(x, self.epsilon)
        self.recall = lambda x: recall(x, self.epsilon)
        self.f_score = lambda x: f_score(x, self.epsilon)
        self.calc_rank_score = calc_rank_score

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((self.host, self.port))

    def spin(self):
        
        data_merged = Manager().dict()
        data_merged["WRITTEN_LOGS"] = 0
        data_merged["NUM_CLIENTS"] = 1
        data_merged["LAST_LOGGER_CONNECTION"] = 0
        data_merged["RUNNING_CONNECTION"] = 0
        data_merged["LOGGING_CONNECTION"] = 0
        data_merged["RETURN_CONNECTION"] = 0
        data_merged["DO_LOGGING"] = False
        data_merged["CURRENT_AP"] = 0
        data_merged["DATA"] = {}

        process_list = []

        print("Listening on ", self.host, ":", self.port)
        self.sock.listen(10000) # huge number of clients that can be queued so no one is rejected

        received_connections = -1

        # because socket.accept is blocking we use select for its timeout
        # so every second we check if "forever" is over.
        interrupted = False
        while not interrupted and data_merged["LOGGING_CONNECTION"] >= 0:
            try:
                r, w, e = select.select((self.sock,), (), (), 1)
                for l in r:
                    conn, address = self.sock.accept()

                    received_connections += 1

                    # if self.debug: print("\n## Accepting connection from {}:{} ## [{}]".format(*address, received_connections))
                    
                    p = Process(target=self.process_request, args=(conn, data_merged, received_connections), daemon=True)
                    p.start()
                    process_list.append(p)

                    # remove old processes
                    i = 0
                    while i < len(process_list):
                        if not process_list[i].is_alive():
                            del process_list[i]
                        else:
                            i += 1

            except KeyboardInterrupt as e:
                print("Exiting because of Keyboard interrupt ...")
                interrupted = True
        
        for p in process_list:
            if p.is_alive():
                print("\x1b[1;33mTerminating process!\x1b[0m")
                # terminate all remaining processes after logger is closed
                p.terminate()
                p.join()
            else:
                p.join()

        self.sock.close()

    def spin_logger(self, data_dict, data_merged):

        print(f"Starting logger {data_merged['WRITTEN_LOGS'] + 1} in " + data_dict["TRAINING_PATH"] + f" for {data_dict['NUM_CLIENTS']} clients")

        out_path = os.path.join(data_dict["TRAINING_PATH"], "tcplogger")
        os.makedirs(out_path, exist_ok=True)

        data_merged["NUM_CLIENTS"] = data_dict["NUM_CLIENTS"]

        self.writer = SummaryWriter(out_path)
        
        if "PREFIX" in data_dict.keys():
            self.pref = data_dict["PREFIX"] if data_dict["PREFIX"].endswith("/") else (data_dict["PREFIX"] + "/")

        data_merged["RUNNING_CONNECTION"] += 1
        data_merged["LOGGING_CONNECTION"] = 1

        while data_merged["LOGGING_CONNECTION"] > 0:
            # while connection is not closed
            while not data_merged["DO_LOGGING"] and data_merged["LOGGING_CONNECTION"] > 0:
                # wait for logging to be activated
                time.sleep(SLEEP_TIME)

            if data_merged["DO_LOGGING"]:
                out_dict = self.log_to_tb(data_merged, data_merged["LOGGING_CONNECTION"] // data_merged["NUM_CLIENTS"])

                # if self.cb_fun is not None:
                #     rank_score = self.cb_fun(rank_score, data_merged["LOGGING_CONNECTION"] // data_merged["NUM_CLIENTS"])
                print("LOGGING", out_dict, data_merged["LOGGING_CONNECTION"] // data_merged["NUM_CLIENTS"], data_merged["RUNNING_CONNECTION"])
                # reset data and store current ap and increase return connection so first process stops waiting and starts returning
                # if self.debug: print("DATA", data_merged, "\n rank_score", rank_score)
                data_merged["DATA"] = {}
                data_merged["MERGED_OUT"] = out_dict
                data_merged["DO_LOGGING"] = False
                data_merged["RETURN_CONNECTION"] += 1

        self.writer.close()
        data_merged["WRITTEN_LOGS"] += 1
        return True

    def receive_dict(self, conn):
        b_len = receive_bytes(conn, 4, dtype=DT, debug_str="Dictsize")

        # Receive all data
        data_dict = None
        if b_len > 0:

            data = b""
            while len(data) < b_len:
                data += conn.recv(b_len)

            data_dict = pickle.loads(data)
        
        return b_len >= 0, data_dict

    def process_request(self, conn, data_merged, received_connections):
        # Receive data length
        _alive, data_dict = self.receive_dict(conn)

        # Receive all data
        if data_dict is not None:

            while data_merged["RUNNING_CONNECTION"] != received_connections or data_merged["DO_LOGGING"]:
                # wait for connection to be allowed to log
                time.sleep(SLEEP_TIME)

            if "TRAINING_PATH" in data_dict.keys():
                conn.close()
                out_ = self.spin_logger(data_dict, data_merged)
                return out_

            print(f"Processing request {received_connections}:\n", data_dict)

            data_temp = data_merged["DATA"]
            for k, v in data_dict.items():
                if "_apraw" in k:
                    data_temp[k] = np.concatenate([data_temp[k], v]) if k in data_temp.keys() else v
                elif "_cmraw" in k:
                    data_temp[k] = data_temp[k] + v if k in data_temp.keys() else v
                else:
                    if k in data_temp.keys():
                        v_sum, n = data_temp[k]
                        data_temp[k] = [v_sum * n / (n + 1) + v / (n + 1), n + 1]
                    else:
                        data_temp[k] = [v, 1]
            data_merged["DATA"] = data_temp
            
            if data_merged["LOGGING_CONNECTION"] % data_merged["NUM_CLIENTS"] == 0:
                data_merged["DO_LOGGING"] = True

            data_merged["LOGGING_CONNECTION"] += 1
            data_merged["RUNNING_CONNECTION"] += 1

            # return merged result 
            while data_merged["RETURN_CONNECTION"] != (received_connections - data_merged["LAST_LOGGER_CONNECTION"]):
                # wait for connection to be allowed to return result
                time.sleep(SLEEP_TIME)

            # if self.debug: print(f"Returning for connection {received_connections}")

            # increase return connection not if it is last connection so we wait again with the first new connection until result is merged
            if data_merged["RETURN_CONNECTION"] % data_merged["NUM_CLIENTS"] != 0:
                data_merged["RETURN_CONNECTION"] += 1

            # first increase then send to prevent waiting for slow connections
            data_string = pickle.dumps(data_merged["MERGED_OUT"])
            conn.sendall(np.array(len(data_string), dtype=DT).tobytes())
            conn.sendall(data_string)
            conn.close()
        else:
            conn.close()

            while data_merged["RUNNING_CONNECTION"] != received_connections or data_merged["DO_LOGGING"]:
                # wait for connection to be allowed to close
                time.sleep(SLEEP_TIME)

            if _alive:

                data_merged["RUNNING_CONNECTION"] += 1
                data_merged["LAST_LOGGER_CONNECTION"] = data_merged["RUNNING_CONNECTION"]

                # close current logger
                data_merged["LOGGING_CONNECTION"] = 0
                data_merged["RETURN_CONNECTION"] = 0
                data_merged["DO_LOGGING"] = False
                data_merged["CURRENT_AP"] = 0
                data_merged["DATA"] = {}
                print("Closing logger ...")

            else:
                # shutdown
                data_merged["LOGGING_CONNECTION"] = -1
                print("Shutting down ...")


    def log_to_tb(self, data_merged, it):

        out_dict = {}

        for k, v in data_merged["DATA"].items():
            if "_apraw" in k:
                y_true = (v > 0).astype(np.int32)
                x = 2 * y_true - v
                out_dict["ap"] = average_precision_score(y_true=y_true, y_score=x)
                self.writer.add_scalar(self.pref + k.replace("_", "/").replace("raw", ""), out_dict["ap"], it)

                out_dict["rank_score"], sorted_inds, y_cum = self.calc_rank_score(x, y_true, sort=True, return_inds=True, return_cumsum=True)
                self.writer.add_scalar(self.pref + 'validation/rank_score', out_dict["rank_score"], it)
                
                #create precision recall curve
                precision, recall, thresholds = precision_recall_curve(y_true, x)
                fig, axs = plt.subplots(1, 2)

                axs[0].plot(recall, precision, label="ROC", color='purple')
                axs[0].set_title('Precision-Recall Curves')
                axs[0].set_ylabel('Precision')
                axs[0].set_xlabel('Recall')
                axs[0].set_xlim([0, 1])
                axs[0].set_ylim([0, 1])
                
                axs[1].plot(thresholds, precision[:-1], label="precision", color='blue')
                axs[1].plot(thresholds, recall[:-1], label="recall", color='orange')
                axs[1].plot(x[sorted_inds].squeeze(), y_cum.squeeze(), label="y_cumsum", color='red')
                axs[1].set_title('Curves')
                axs[1].set_xlabel('thresholds')
                axs[1].set_xlim([0, 1])
                axs[1].set_ylim([0, 1])
                axs[1].legend()

                self.writer.add_figure(self.pref + k.split("_")[0] + "/prcurve", fig, it)
                # self.writer.add_pr_curve(self.pref + k.split("_")[0] + "/prcurve", (v > 0).astype(np.int32), 2 * (v > 0).astype(np.int32) - v, it)
            elif "_cmraw" in k:
                out_dict["weighted_acc"] = self.weighted_acc(v)
                self.writer.add_scalar(self.pref + k.split("_")[0] + "/weighted_acc", out_dict["weighted_acc"], it)

                out_dict["precision"] = self.precision(v)
                self.writer.add_scalar(self.pref + k.split("_")[0] + "/precision", out_dict["precision"], it)

                out_dict["recall"] = self.recall(v)
                self.writer.add_scalar(self.pref + k.split("_")[0] + "/recall", out_dict["recall"], it)

                out_dict["fscore"] = self.f_score(v)
                self.writer.add_scalar(self.pref + k.split("_")[0] + "/fscore", out_dict["fscore"], it)
            else:
                out_dict[k.replace("_", "/")] = v[0]
                self.writer.add_scalar(self.pref + k.replace("_", "/"), v[0], it)
        
        self.writer.flush()
        return out_dict


def weighted_acc(confusion_mat, epsilon):
    return (confusion_mat[0, 0] / (confusion_mat[0, :].sum() + epsilon) + confusion_mat[1, 1] / (confusion_mat[1, :].sum() + epsilon)) / 2

def recall(confusion_mat, epsilon):
    return confusion_mat[1, 1] / (epsilon + np.sum(confusion_mat[1, :]))

def precision(confusion_mat, epsilon):
    return confusion_mat[1, 1] / (epsilon + np.sum(confusion_mat[:, 1]))

def f_score(confusion_mat, epsilon):
    vrecall = recall(confusion_mat, epsilon)
    vprecision = precision(confusion_mat, epsilon)
    return 2 * vrecall * vprecision / (epsilon + vrecall + vprecision)

def calc_rank_score(x, y, sort=True, return_inds=False, return_cumsum=False):
    if sort:
        inds = np.argsort(x.squeeze())
        y_sorted = y.squeeze()[inds]
    else:
        y_sorted = y
    # print(x.squeeze(), dy.squeeze(), inds, y_sorted)
        
    y_true = y_sorted.sum()
    y_false = y_sorted.shape[0] - y_true

    y_cum = np.cumsum(y_sorted)

    y_perfect = (y_true * (y_true + 1) / 2)
    y_worst = y_perfect / (y_perfect + y_true * y_false)
    
    out = [(y_perfect / y_cum.sum() - y_worst) / (1 - y_worst)]

    if return_inds and sort:
        out.append(inds)
    if return_cumsum:
        out.append(y_cum / y_cum[-1])

    return out if len(out) > 1 else out[0]


def receive_bytes(conn, num_bytes, dtype=DT, debug_str=""):
    data = conn.recv(num_bytes)
    if not data:
        print(f"Error in {debug_str}: No bytes received - Connection closed?")
        return None
    elif len(data) < num_bytes:
        print(f"Error in {debug_str}: Too few bytes received - Connection closed?")
        raise None
    else:
        return np.frombuffer(data, dtype=dtype)[0]



def log_dict(host, port, data_dict, receive_result=True):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect((host, port))
        data_string = pickle.dumps(data_dict)
        s.sendall(np.array(len(data_string), dtype=DT).tobytes())
        s.sendall(data_string)

        if receive_result:
            b_len = receive_bytes(s, 4, dtype=DT, debug_str="Dictsize")
            if b_len > 0:

                data = b""
                while len(data) < b_len:
                    data += s.recv(b_len)

                out_dict = pickle.loads(data)
                return out_dict
    return {}


def start_logger(host, port, training_path, num_clients, pref=""):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect((host, port))
            data_string = pickle.dumps({'TRAINING_PATH': training_path, "NUM_CLIENTS": num_clients, "PREFIX": pref})
            s.sendall(np.array(len(data_string), dtype=DT).tobytes())
            s.sendall(data_string)
        return True
    except Exception as e:
        print(e)
        return False


def close_logger(host, port):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect((host, port))
            s.sendall(np.array(0, dtype=DT).tobytes())
        return True
    except Exception as e:
        print(e)
        return False


def shutdown_logger(host, port):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect((host, port))
            s.sendall(np.array(-1, dtype=DT).tobytes())
        return True
    except Exception as e:
        print(e)
        return False


if __name__ == "__main__":

    ap = argparse.ArgumentParser(description="Dataset generation script")
    ap.add_argument('-lh', '--log_host', type=str, default="172.21.6.191", help="tcp ip adress of host pc for logging")
    ap.add_argument('-lp', '--log_port', type=int, default=12345, help="tcp port of host pc for logging")
    args = ap.parse_args()

    s = TCPLoggerServer(args.log_host, args.log_port)
    s.spin()