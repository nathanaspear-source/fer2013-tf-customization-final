python src/train.py --model baseline
python src/train.py --model augmented
python src/train.py --model custom
python src/train.py --model custom --activation relu
python src/train.py --model custom --activation hardswish
python src/train.py --model custom --loss ls
python src/train.py --model custom --loss focal
python src/train.py --model custom --block plain --no-se