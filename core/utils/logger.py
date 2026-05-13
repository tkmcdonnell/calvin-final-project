import os

from torch.utils.tensorboard import SummaryWriter


class TensorBoardLogger:
    def __init__(self, save_dir, config=None):
        self.save_dir = save_dir
        self.config = config
        self._logger = SummaryWriter(os.path.join(self.save_dir, "tensorboard"))

    def close(self):
        self._logger.close()

    def append(self, data: dict, step):
        for k, v in data.items():
            self.add_scalar(k, v, step)

    def add_scalar(self, key, value, step):
        if value is not None:
            self._logger.add_scalar(key, value, step)


class MetaLogger:
    def __init__(self, save_dir, config, loggers=("tensorboard",)):
        self.save_dir = save_dir
        self.config = config
        self._loggers = {"tensorboard": TensorBoardLogger(save_dir, config)}
        self.tb = self._loggers["tensorboard"]._logger

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        for logger in self._loggers.values():
            logger.close()

    def append(self, data: dict, step):
        for logger in self._loggers.values():
            logger.append(data, step)

    def add_scalar(self, key, value, step):
        for logger in self._loggers.values():
            logger.add_scalar(key, value, step)
