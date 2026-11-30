#local imports
from models.losses import MAELoss, factorial_SA_SDR
from models.tfgridnet.tfgridnetv2 import * 
from training.datasets import *
from training.tfgridnet_trainer import SpeechSeparationTrainer

#pytorch imports
import torch
from torch.utils.data import DataLoader
import torch.optim.lr_scheduler as lr 

"""
interact command: 
srun --account=bjor-delta-gpu --partition=gpuA100x4-interactive --nodes=1 --ntasks=1 --gpus-per-node=1 --cpus-per-task=16 --mem=60g --time=01:00:00 --pty bash
"""

config = {
    "device": "cuda" if torch.cuda.is_available() else "cpu", 
    #model 
    'num_speakers': 2,  
    'num_mics': 2, 
    "stft_parameters": {
        "n_fft": 512,
        "hop_length":  512 // 2,
        "win_length": 512,
        "in_channels": 2, #mixes are binaural
        "out_channels": 1, #separations are monaural
        "window": "hann"
    }, 

    #datasets
    "train_root": "/home/clem3nti/projects/SpatialSoundMix/r_data/train", 
    "val_root": "/home/clem3nti/projects/SpatialSoundMix/r_data/val", 
    "test_root": "/home/clem3nti/projects/SpatialSoundMix/r_data/test", 
    "clip_length": 4, 
    "random_slices": True, 
    "sample_rate": 44100, 
    'd_sample_rate': 16000, 

    #training
    'lr': 5e-4, 
    'batch_size_train': 4, 
    'batch_size_val': 2, 
    'batch_size_inf': 1,
    'epochs': 40, 
    'warmup_epochs': None, 
    'grad_acum': True, 
    'grad_acum_steps': 1, 
    'mixed_precision': True, 
    'batch_scheduler': True, 
    'checkpointing': True, 
    'full_val_steps': 5, 

    #lr scheduler
    'pct_start': 0.05, 
    'div_factor': 25, 
    'final_div_factor': 1e3, 

    #dataloaders
    'num_workers': 10, 
    'pin_memory': True,
    'persistent_workers': False, 
    'prefetch_factor': 8,

    #inference
    "inf_chunksize": 64000, 
    "inf_hopsize": 64000 // 4, 

    #wandb
    'wandb_key': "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", 
    'use_wandb': True, 
    'run_name': "ablation:damped_and_shortened_ears_spatial_net",

    #saving
    'model_save_path': "/home/clem3nti/projects/SpatialSoundMix/checkpoints", 
    'resume': False, 
    'model_load_path': "/home/clem3nti/projects/SpatialSoundMix/checkpoints/best_val_loss_train_state.pth", 
    
    #set testing mode for only running inference
    'test': False, 
    'test_write_path': "/home/clem3nti/projects/SpatialSoundMix/test_audio", 
    'test_model_path': "/home/clem3nti/projects/SpatialSoundMix/checkpoints/run10_SPNet_16dbsdr/train_state.pth",
}

def train(config): 
    print(f"device {config['device']}")
    model = TFGridNetV2(
        None, 
        n_srcs=config['num_speakers'], 
        n_fft=config['stft_parameters']['n_fft'],
        stride=config['stft_parameters']['hop_length'],
        window="hann",
        n_imics=config['num_mics'],
        n_layers=6,
        lstm_hidden_units=192,
        attn_n_head=4,
        attn_approx_qk_dim=512,
        emb_dim=48,
        emb_ks=4,
        emb_hs=1,
        activation="prelu",
        eps=1.0e-5,
        use_builtin_complex=False,
        checkpointing = config['checkpointing'], 
    ).to(config['device'])
    print("model initialized")


    print("training functions initialized")

    train_dataset = SpatialSoundMixStaticDataset(
        config['train_root'], 
        config['num_speakers'], 
        clip_length=config['clip_length'], 
        random_slices=config['random_slices'], 
        sample_rate = config['sample_rate'], 
        d_sample_rate=config['d_sample_rate'],
    )
    
    val_dataset = SpatialSoundMixStaticDataset(
        config['val_root'], 
        config['num_speakers'], 
        clip_length=config['clip_length'], 
        random_slices=False, 
        sample_rate = config['sample_rate'], 
        d_sample_rate=config['d_sample_rate'],
    )

    inf_dataset = SpatialSoundMixInferenceDataset(
        config['test_root'], 
        config['num_speakers'], 
        sample_rate = config['sample_rate'], 
        d_sample_rate=config['d_sample_rate'],
    )
    print("datasets loaded")

    train_loader = DataLoader(
        dataset=train_dataset, 
        batch_size=config['batch_size_train'],
        num_workers=config['num_workers'], 
        persistent_workers=config['persistent_workers'], 
        pin_memory=config['pin_memory'], 
        prefetch_factor=config['prefetch_factor'], 
        shuffle=True
    )

    val_loader = DataLoader(
        dataset = val_dataset,
        batch_size=config['batch_size_val'],
        num_workers=config['num_workers'], 
        persistent_workers=config['persistent_workers'], 
        pin_memory=config['pin_memory'], 
        prefetch_factor=config['prefetch_factor'], 
        shuffle=False
    )

    inf_loader = DataLoader(
        dataset = inf_dataset,
        batch_size=config['batch_size_inf'],
        num_workers=config['num_workers'], 
        persistent_workers=config['persistent_workers'], 
        pin_memory=config['pin_memory'], 
        prefetch_factor=config['prefetch_factor'], 
        shuffle=False
    )

    print("dataloaders initialized")

    loss = factorial_SA_SDR(config['num_speakers'])
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    # lr_scheduler = lr.CosineAnnealingLR(optimizer, config['epochs'])
    total_steps = config['epochs'] * len(train_loader) // config['grad_acum_steps']
    lr_scheduler = lr.OneCycleLR(
        optimizer, 
        max_lr=config['lr'], 
        total_steps=total_steps, 
        pct_start=config['pct_start'], 
        div_factor=config['div_factor'],
        final_div_factor=config['final_div_factor'], 
    )


    trainer = SpeechSeparationTrainer(
        model, config['num_speakers'], 
        config['stft_parameters'], optimizer, loss, 
        lr_scheduler, config['batch_scheduler'],
        train_loader, val_loader, inf_loader, 
        config['inf_chunksize'], config['inf_hopsize'], 
        config['grad_acum_steps'], config['wandb_key'], 
        sample_rate = config['d_sample_rate'], 
        mixed_precision=config['mixed_precision'], 
        use_wandb=config['use_wandb'], 
        device=config['device'],
    )

    if config['test']: 
        print("running test separations")
        trainer.load_train_state(config['test_model_path'])
        trainer.validate_epoch()
        trainer.validate_full_separations(
            write_separations=True, 
            separations_write_path=config["test_write_path"]
        )

    else: 
        print("trainer initialized beginning training")
        trainer.train(
            config['epochs'], 
            config, 
            config['model_save_path'], 
            config['run_name'],
            resume = config['resume'], 
            model_load_path = config['model_load_path'], 
            full_val_steps = config['full_val_steps'], 
        )

if __name__ == "__main__": 
    train(config)