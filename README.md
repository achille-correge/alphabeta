## About this project

This repo is an alphabeta-based chess engine that I made. It works with some pseudo UCI commands (I didn't properly implement UCI yet, the go command wtime/btime give the time to check the next move).
There are still a lot of things to do, it is not finished at all!

I took some inspirations in [the chess programming wiki](https://www.chessprogramming.org) and also for some things from [Sebastian Lague chess programing youtube series](https://www.youtube.com/watch?v=_vqlIPDR2TU&list=PLFt_AvWsXl0cvHyu32ajwh2qU1i6hl77c).


## To run the project
### requirements
You have to install libonnxruntime-dev
### Running it
Have a cnn in `/usr/local/share/felabot/cnn_18_3232_16_int8.onnx`

It can be created via all the python files in `nn/cnn_src`.

I might update the weights later and modify the make so it automatically installs it at the right place.

## Features
* UCI basic compatibility (not much options though)
* Iterative deepening negamax alphabeta
* A CNN eval (with Pesto still in the code but not in use)
* Bitboards / Magic bitboards move generation
* Transposition tables (1<<24 default)
* Basic move ordering with: prio moves (deepening), captures (MVV-LVA), killer moves
* Quiescence search for captures (and Depth extension for checks iirc?)
* Speed up to 6M nps for Pesto's eval (only 200k with cnn, even though it's better. That's why we want NNUE)

## To do
* A lot, see [TODO.txt](./TODO.txt)
* Update cnn to nnue
* Some code cleaning and optimizations
* And a lot of chess optimizations (again, see [TODO.txt](./TODO.txt))
* In the future another alphazero like MC-NN based engine