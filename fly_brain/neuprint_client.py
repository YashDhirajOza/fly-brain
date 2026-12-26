import os
from neuprint import Client

DATASET = "male-cns:v0.9"  # whole-CNS reconstruction with NT sign predictions
SERVER = "neuprint.janelia.org"


def get_client() -> Client:
    token = os.environ.get("NEUPRINT_TOKEN")
    if not token:
        raise RuntimeError(
            "NEUPRINT_TOKEN env var not set. Get a free token at neuprint.janelia.org "
            "and set it before running (PowerShell: $env:NEUPRINT_TOKEN='...')."
        )
    return Client(SERVER, dataset=DATASET, token=token)
