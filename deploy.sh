#!/bin/bash
docker build -t helmet-detection .
docker run --gpus all -p 7860:7860 helmet-detection