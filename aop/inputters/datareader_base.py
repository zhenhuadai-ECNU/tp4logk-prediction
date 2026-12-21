class DataReaderBase:
    @classmethod
    def from_opt(cls, opt):
        return cls()

    @staticmethod
    def _read_file(path):
        with open(path, "rb") as stream:
            for line in stream:
                yield line

    def read(self, data, side, src_dir):
        raise NotImplementedError
