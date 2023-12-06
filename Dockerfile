FROM python:3.9
LABEL authors="tomcarter"

WORKDIR ./

ADD ./src ./src
ADD ./setup.py ./setup.py
ADD ./pyproject.toml ./pyproject.toml
ADD ./stable_requirements.txt ./stable_requirements.txt
ADD ./default-model-config.yaml ./default-model-config.yaml
ADD ./default-tokenization.json ./default-tokenization.json
ADD ./default-pred-eval-config.yaml ./default-pred-eval-config.yaml

RUN pip install --upgrade pip
RUN pip install -e . -c stable_requirements.txt
