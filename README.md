## Face Recognition for the world
This is a simple face recognition system written in python, it takes video, creates snapshots, generate pickle and store in GCP.
To verify, take video pass to the verify api and it will return success or failed response.

It is built on Flask Web Framework with endpoinf for enroll, verify and setup GCP credentials

## Run
1. Activate virtual Env and pip install requirements.
2. gunicorn -c dev.py #startup server

## Data retention
- `verify` deletes the uploaded video on every result.
- A daily thread deletes `error_cases/` videos older than 30 days.
- `POST /delete-user-data` with `{"username": ...}` deletes a worker's enrolment and check-in frames, error videos, local encodings and bucket encodings. It needs the header `Authorization: Bearer <FACE_SERVICE_TOKEN>`; set `FACE_SERVICE_TOKEN` in `.env`. Without it the endpoint refuses every call.

## Test
`python -m unittest discover tests`
