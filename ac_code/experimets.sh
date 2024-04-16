#!/usr/bin/env bash



epochs=10
run_dataset()
{
echo "$1 $2"
python train_ls.py --dir_path=$1 --epochs=$epochs --warm_up=5 --discount=$2 >> out &
}


run_all()
{
for path in "domset/4-12-0.2" "kclique/3-20-0.05" "kcolor/5-20-0.5"
do	
    run_dataset $path
done 
}

#200-852
run_randsat()
{
path="../data/rand3sat/$1"
echo $path
for d in 0.5
do
    run_dataset $path $d
done
}

run_randsat "75-320"
