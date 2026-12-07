FROM python:3.13-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates

ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin/:$PATH"

WORKDIR /code

COPY pyproject.toml uv.lock /code/
ENV UV_PYTHON_DOWNLOADS=never
RUN uv sync --frozen

COPY ./app /code/app
COPY assignment5/gpt_model.py /code/assignment5/gpt_model.py
COPY assignment5/inference.py /code/assignment5/inference.py
COPY assignment5/gpt_base.pt /code/assignment5/gpt_base.pt
COPY assignment5/gpt_rl.pt /code/assignment5/gpt_rl.pt

CMD ["uv", "run", "fastapi", "run", "app/main.py", "--port", "80"]