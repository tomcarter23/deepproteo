FROM python:3.9
LABEL authors="tomcarter"

WORKDIR ./

ADD ./src ./src
ADD ./setup.py ./setup.py
ADD ./pyproject.toml ./pyproject.toml
ADD ./stable_requirements.txt ./stable_requirements.txt

RUN pip install --upgrade pip
RUN pip install -e . -c stable_requirements.txt
