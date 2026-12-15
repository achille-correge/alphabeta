## About this project

This repo is an alphabeta-based chess engine that I made. It works with some UCI commands (I haven't fully implemented UCI yet, a lot of very useful parameters are missing, see the footnote for the uci commands available).
There are still a lot of things to do, it is not finished at all!

I took some inspirations in [the chess programming wiki](https://www.chessprogramming.org) and also for some things from [Sebastian Lague chess programing youtube series](https://www.youtube.com/watch?v=_vqlIPDR2TU&list=PLFt_AvWsXl0cvHyu32ajwh2qU1i6hl77c).

You can see it playing (or even maybe have the chance to play with it) with the username [@felabot](https://lichess.org/@/felabot/all) on [lichess](https://lichess.org/@/felabot/all).


## To run the project
### requirements

You have to install libonnxruntime-dev

The gcc pipeline

### Running it
* Have the feature accumulator and vnni of the nnue in `/usr/local/share/felabot/ft_acc_HKP_256_3232_v3.bin` and `/usr/local/share/felabot/head_vnni_nnue_HKP_256_3232_v3_int16.bin`

These files can be created via all the python files in `nn/nnue/src`. See footnotes on how to train them

I might update the weights later and make a script that automatically downloads the weights and install at the right place.

* `make`
* The binary is in `builds` and runs (with uci)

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
* Update nnue
* Some code cleaning and optimizations, better UCI handling
* And a lot of chess optimizations (null moves, LMR... again, see [TODO.txt](./TODO.txt))
* In the future another alphazero like MC-NN based engine


## Footnotes

### Uci commands
    - uci
    - isready
    - setoptions with
        * Move Overhead
        * Hash
        * Clear Hash
    - position with
        * startpos
        * fen
        * moves after that ofc
    - go with
        * depth
        * wtime / btime
        * winc / binc
    - quit
    - ucinewgame
    
    - not uci but bench to try the bot on a few position

### Training the nnue

Steps:
* python nn/nnue_src/nnue.py # with MODE = "preprocess".
* python nn/nnue_src/train_nnue.py.
* Set MODE = "export" and run nnue.py again, then quantization_nnue.py, then export_vnni.py.
* Copy the two .bin files to /usr/local/share/felabot/, then run your SPRT test.
