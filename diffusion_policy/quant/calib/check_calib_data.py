import torch
import click 
import numpy as np

@click.command()
@click.option('-d', '--data_path', required=True)
def main(data_path):
    data = torch.load(data_path, map_location="cpu")
    for i, item in enumerate(data[:3]): 
        print(f"[{i}] type : {item})")
        print("0:", np.shape(item[0]))
        print("1:", np.shape(item[1]))
        print("2:", np.shape(item[2]))


    print(type(data))
    print(len(data))

if __name__ == '__main__':
    main()