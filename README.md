# Delivery Route Optimizer (OpenEnv)

## Problem
Optimize delivery route for an agent visiting multiple locations.

## Environment
- Agent starts at location 0
- Must visit all delivery points

## Actions
- Select next location index

## Observation
- Current location coordinates

## Reward
- Shorter distance = higher reward
- Traffic penalty applied to certain locations
- Reward normalized between 0 and 1

## Features
- Greedy optimization strategy
- Real-world simulation (distance + traffic)
- Multi-location delivery system

## How to Run
python inference.py