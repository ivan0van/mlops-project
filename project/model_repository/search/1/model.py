import os

import faiss
import numpy as np
import triton_python_backend_utils as pb


class TritonPythonModel:
    def initialize(self, args):
        self.index = faiss.read_index(os.environ["INDEX_PATH"])
        if self.index.d != 256 or self.index.ntotal < 5:
            raise ValueError("catalog does not match model configuration")

    def execute(self, requests):
        replies = []
        for request in requests:
            vector = pb.get_input_tensor_by_name(request, "EMBEDDING").as_numpy()
            if not np.isfinite(vector).all() or not np.any(vector):
                reply = pb.InferenceResponse(error=pb.TritonError("expected finite nonzero embedding"))
            else:
                _, ids = self.index.search(vector.reshape(1, -1), 5)
                reply = pb.InferenceResponse(output_tensors=[pb.Tensor("NEIGHBOR_IDS", ids[0])])
            replies.append(reply)
        return replies
