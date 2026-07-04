## config.py

# Model architecture
VOCAB_SIZE = 21
N_EMBED = 384
N_HEADS = 6
HEAD_SIZE = N_EMBED // N_HEADS 
BLOCK_SIZE = 512 # 370 mean protein length
BATCH_SIZE = 64
N_LAYERS = 6
DROPOUT = 0.2

#Training
LEARNING_RATE = 1e-3
MAX_ITERS = 15000 # total number of steps the training runs
EVAL_EVERY = 500 # val loss is checked at every EVAL_EVERY steps
EVAL_ITERS = 50 # when evaluating, how many batches to average

#Saving checkpoints and logs
CHECKPOINT_DIR = 'outputs/checkpoints'
LOG_DIR = 'outputs/logs'