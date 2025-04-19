import os

import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from utils.data_utils import load_subject_data


class CustomDataset(Dataset):
    def __init__(self, subject_list, data_path, preprocessed_path, label_mapping, transform=None, model_type=None, device='cpu'):
        self.subject_list = subject_list
        self.data_path = data_path
        self.preprocessed_path = preprocessed_path
        self.label_mapping = label_mapping
        self.transform = transform
        self.device = device

        self.topology = None
        if model_type == 'GGN':
            topology_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'combined_topology.pt')
            self.topology = torch.load(topology_path).to(device)

        self.samples = []
        print(f"Initializing dataset for subjects: {self.subject_list}")
        for subject_id in tqdm(subject_list, desc="Loading subjects", unit="subject"):
            try:
                X, y = load_subject_data(subject_id, data_path, label_mapping)
                if X is not None:
                    self.samples.extend([{'subject': subject_id, 'trial_idx': i} for i in range(len(X))])
                else:
                    print(f"  Warning: No data found for subject {subject_id}.")
            except Exception as e:
                print(f"  Warning loading subject {subject_id}: {e}")

        print(f"CustomDataset initialized with {len(self.samples)} samples.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        subject_id, trial_idx = sample['subject'], sample['trial_idx']

        try:
            X, y = self.load_tensor_data(subject_id, self.preprocessed_path)
            if X is None:
                raise RuntimeError(f"No data for subject {subject_id}")

            x_trial = torch.tensor(X[trial_idx], dtype=torch.float32)
            y_label = torch.tensor(y[trial_idx], dtype=torch.long)

            if self.transform:
                x_trial = self.transform(x_trial)

            x_trial = x_trial.to(self.device)

            return (x_trial, self.topology, y_label) if self.topology is not None else (x_trial, y_label)

        except Exception as e:
            print(f"Error accessing sample {idx} (subject: {subject_id}, trial: {trial_idx}): {e}")
            raise

    def load_tensor_data(self, subject_name, data_path):
        try:
            X = torch.load(os.path.join(data_path, f"{subject_name}_X.pt"))
            y = torch.load(os.path.join(data_path, f"{subject_name}_y.pt"))
            return X, y
        except FileNotFoundError:
            raise FileNotFoundError(f"No preprocessed data found for {subject_name} in {data_path}")