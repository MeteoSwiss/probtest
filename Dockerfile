# Use the official Python base image with your desired version
FROM python:3.10-slim

# Set environment variables
ENV TZ=Europe/Zurich
ENV PYTHONUNBUFFERED=1

# Install necessary dependencies
RUN apt-get update && apt-get install -y \
    wget \
    bzip2 \
    ca-certificates \
    curl \
    git \
    # Install tzdata to set the timezone, otherwise parsing timing logs (and the
    # timing tests) will fail with
    # ValueError: time data 'Sun Jun 26 20:11:23 CEST 2022' does not match format '%a %b %d %H:%M:%S %Z %Y'
    tzdata \
    && apt-get clean


RUN mkdir -p /etc/ld.so.conf.d
COPY . /probtest

# Set the working directory
WORKDIR /probtest

# Install probtest and the test tools with the locked dependency versions
RUN pip install --upgrade pip
RUN pip install -c requirements/base.txt . -r requirements/test.txt

# Test probtest (against the installed package)
RUN pytest -v -s --cov --cov-report=term tests/

SHELL ["/bin/bash", "-c"]
ENTRYPOINT ["probtest"]
