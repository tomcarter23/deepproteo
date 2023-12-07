FROM python:3.9
LABEL authors="tomcarter"


COPY . ./deepproteo

WORKDIR ./deepproteo

RUN pip install --upgrade pip
RUN pip install -e . -c stable_requirements.txt
