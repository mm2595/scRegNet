from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, List
import yaml
import json
from pathlib import Path


@dataclass
class ModelConfig:
    gene_input_dim: int = 416
    gene_hidden_dim: int = 256
    gene_latent_dim: int = 256
    num_sage_layers: int = 4
    num_attention_layers: int = 2
    num_attention_heads: int = 8
    sparse_top_k: Optional[int] = None

    n_genes: int = 38563
    min_gene_channels: int = 2
    cell_embedding_dim: int = 256
    cell_hidden_dims: List[int] = field(default_factory=lambda: [2048, 1024, 512, 256])
    n_protocols: int = 10
    n_tissues: int = 50
    n_species: int = 5
    n_cell_types: Optional[int] = None
    token_embed_dim: int = 16

    decoder_rank: int = 32

    grn_rank: int = 16

    dropout: float = 0.1
    use_batch_norm: bool = False
    use_layer_norm: bool = True

    use_gradient_checkpointing: bool = False


@dataclass
class PretrainConfig:
    num_epochs: int = 100
    batch_size: int = 64
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    mask_rate: float = 0.15
    beta_anneal_epochs: int = 50
    beta_min: float = 0.1
    beta_max: float = 1.0
    variance_reg_weight: float = 0.0
    center_loss_weight: float = 0.0
    save_frequency: int = 10

    gene_encoder_update_freq: int = 5
    use_data_parallel: bool = False
    use_torch_compile: bool = False

    checkpoint_every_n_epochs: Optional[int] = None
    early_stopping_patience: Optional[int] = None
    early_stopping_min_delta: float = 0.001


@dataclass
class FinetuneConfig:
    num_epochs: int = 50
    batch_size: int = 64
    learning_rate: float = 1e-3
    cell_encoder_lr_factor: float = 0.1
    weight_decay: float = 1e-5
    mode: str = 'S0'
    consistency_weight: float = 0.1
    class_balance: bool = True
    save_frequency: int = 10


@dataclass
class AdaptConfig:
    num_epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-4
    edge_learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    mode: str = 'FT-U'
    mask_rate: float = 0.15
    reconstruction_weight: float = 1.0
    edge_weight: float = 1.0
    save_frequency: int = 5


@dataclass
class DataConfig:
    manifest_path: Optional[str] = None
    gene_features_path: Optional[str] = None
    gene_graph_path: Optional[str] = None
    knn_k: int = 10
    knn_metric: str = 'cosine'

    data_path: str = './data'
    expression_file: str = 'expression.h5ad'
    gene_graph_file: str = 'gene_graph.pkl'
    metadata_file: str = 'metadata.csv'
    edge_labels_file: Optional[str] = None
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15
    random_seed: int = 42


@dataclass
class scRegNetConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)
    adapt: AdaptConfig = field(default_factory=AdaptConfig)
    data: DataConfig = field(default_factory=DataConfig)

    device: str = 'cuda'
    checkpoint_dir: str = './checkpoints'
    log_dir: str = './logs'
    use_wandb: bool = False
    wandb_project: str = 'scRegNet'
    wandb_entity: Optional[str] = None
    experiment_name: str = 'default'
    random_seed: int = 42
    num_workers: int = 4

    @classmethod
    def from_yaml(cls, path: str) -> 'scRegNetConfig':
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def from_json(cls, path: str) -> 'scRegNetConfig':
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'scRegNetConfig':
        if 'model' in config_dict and isinstance(config_dict['model'], dict):
            config_dict['model'] = ModelConfig(**config_dict['model'])
        if 'pretrain' in config_dict and isinstance(config_dict['pretrain'], dict):
            config_dict['pretrain'] = PretrainConfig(**config_dict['pretrain'])
        if 'finetune' in config_dict and isinstance(config_dict['finetune'], dict):
            config_dict['finetune'] = FinetuneConfig(**config_dict['finetune'])
        if 'adapt' in config_dict and isinstance(config_dict['adapt'], dict):
            config_dict['adapt'] = AdaptConfig(**config_dict['adapt'])
        if 'data' in config_dict and isinstance(config_dict['data'], dict):
            config_dict['data'] = DataConfig(**config_dict['data'])

        return cls(**config_dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)

    def save_json(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    def update(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                for config_name in ['model', 'pretrain', 'finetune', 'adapt', 'data']:
                    if key.startswith(f'{config_name}_'):
                        attr_name = key[len(config_name) + 1:]
                        config_obj = getattr(self, config_name)
                        if hasattr(config_obj, attr_name):
                            setattr(config_obj, attr_name, value)
                            break

    def validate(self):
        assert self.model.gene_input_dim > 0, "gene_input_dim must be positive"
        assert self.model.gene_hidden_dim > 0, "gene_hidden_dim must be positive"
        assert self.model.gene_latent_dim > 0, "gene_latent_dim must be positive"
        assert self.model.cell_embedding_dim > 0, "cell_embedding_dim must be positive"
        assert self.model.decoder_rank > 0, "decoder_rank must be positive"
        assert self.model.grn_rank > 0, "grn_rank must be positive"
        assert 0 <= self.model.dropout < 1, "dropout must be in [0, 1)"

        assert self.pretrain.num_epochs > 0, "pretrain num_epochs must be positive"
        assert self.pretrain.batch_size > 0, "pretrain batch_size must be positive"
        assert self.pretrain.learning_rate > 0, "pretrain learning_rate must be positive"
        assert 0 <= self.pretrain.mask_rate < 1, "mask_rate must be in [0, 1)"
        assert 0 < self.pretrain.beta_min <= self.pretrain.beta_max, "Invalid beta range"

        assert self.finetune.num_epochs > 0, "finetune num_epochs must be positive"
        assert self.finetune.mode in ['S0', 'S1', 'S2'], "Invalid finetune mode"

        assert self.adapt.num_epochs > 0, "adapt num_epochs must be positive"
        assert self.adapt.mode in ['FT-U', 'FT-F'], "Invalid adapt mode"

        assert 0 < self.data.train_split < 1, "train_split must be in (0, 1)"
        assert 0 < self.data.val_split < 1, "val_split must be in (0, 1)"
        assert 0 < self.data.test_split < 1, "test_split must be in (0, 1)"
        assert abs(self.data.train_split + self.data.val_split + self.data.test_split - 1.0) < 1e-6, \
            "Data splits must sum to 1"

        return True

    def get_model_kwargs(self) -> Dict[str, Any]:
        return {
            'gene_input_dim': self.model.gene_input_dim,
            'gene_hidden_dim': self.model.gene_hidden_dim,
            'gene_latent_dim': self.model.gene_latent_dim,
            'num_sage_layers': self.model.num_sage_layers,
            'num_attention_layers': self.model.num_attention_layers,
            'num_attention_heads': self.model.num_attention_heads,
            'sparse_top_k': self.model.sparse_top_k,
            'n_genes': self.model.n_genes,
            'cell_embedding_dim': self.model.cell_embedding_dim,
            'cell_hidden_dims': self.model.cell_hidden_dims,
            'n_protocols': self.model.n_protocols,
            'n_tissues': self.model.n_tissues,
            'n_species': self.model.n_species,
            'n_cell_types': self.model.n_cell_types,
            'token_embed_dim': self.model.token_embed_dim,
            'decoder_rank': self.model.decoder_rank,
            'grn_rank': self.model.grn_rank,
            'dropout': self.model.dropout,
            'use_batch_norm': self.model.use_batch_norm,
            'use_layer_norm': self.model.use_layer_norm,
        }

    def __str__(self) -> str:
        lines = ["scRegNet Configuration:"]
        lines.append("-" * 40)

        lines.append("Model:")
        lines.append(f"  Gene: {self.model.gene_input_dim}D → {self.model.gene_hidden_dim}D → {self.model.gene_latent_dim}D")
        lines.append(f"  Cell: {self.model.n_genes}D → {self.model.cell_embedding_dim}D")
        lines.append(f"  Decoder rank: {self.model.decoder_rank}")
        lines.append(f"  GRN rank: {self.model.grn_rank}")

        lines.append("\nTraining:")
        lines.append(f"  Pretrain: {self.pretrain.num_epochs} epochs, batch={self.pretrain.batch_size}, lr={self.pretrain.learning_rate}")
        lines.append(f"  Finetune: {self.finetune.num_epochs} epochs, mode={self.finetune.mode}")
        lines.append(f"  Adapt: {self.adapt.num_epochs} epochs, mode={self.adapt.mode}")

        lines.append("\nSettings:")
        lines.append(f"  Device: {self.device}")
        lines.append(f"  Checkpoint: {self.checkpoint_dir}")
        lines.append(f"  Experiment: {self.experiment_name}")

        return "\n".join(lines)


def create_default_config(save_path: Optional[str] = None) -> scRegNetConfig:
    config = scRegNetConfig()

    if save_path:
        if save_path.endswith('.yaml'):
            config.save_yaml(save_path)
        elif save_path.endswith('.json'):
            config.save_json(save_path)
        else:
            config.save_yaml(save_path + '.yaml')

    return config


def load_config(path: str) -> scRegNetConfig:
    if path.endswith('.yaml'):
        return scRegNetConfig.from_yaml(path)
    elif path.endswith('.json'):
        return scRegNetConfig.from_json(path)
    else:
        try:
            return scRegNetConfig.from_yaml(path)
        except:
            return scRegNetConfig.from_json(path)
