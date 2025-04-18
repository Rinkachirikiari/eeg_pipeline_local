import torch
from torch.utils.data import Dataset

from utils.data_utils import load_subject_data


class CustomDataset(Dataset):
    def __init__(self, subject_list, data_path, label_mapping, transform=None):
        self.subject_list = subject_list
        self.data_path = data_path
        self.label_mapping = label_mapping
        self.transform = transform

        self.samples_info = []
        self.cumulative_samples = [0]

        print(f"Initializing dataset for subjects: {self.subject_list}")
        total_samples = 0
        for subject_name in self.subject_list:
            try:
                X_sub, y_sub = load_subject_data(subject_name, self.data_path, self.label_mapping)
                n_samples = X_sub.shape[0]
                self.samples_info.append((subject_name, n_samples))
                total_samples += n_samples
                self.cumulative_samples.append(total_samples)
                del X_sub, y_sub
                torch.cuda.empty_cache()
                print(f"  - Found {n_samples} samples for subject {subject_name}")
            except Exception as e:
                print(f"Error loading data for subject {subject_name} during init: {e}")

        self._length = total_samples
        print(f"Dataset initialized with {self._length} total samples.")

        self._cached_subject_name = None
        self._cached_data = None

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        if idx < 0 or idx >= self._length:
            raise IndexError("Index out of range")

        subject_idx = -1
        for i in range(len(self.cumulative_samples) - 1):
            if self.cumulative_samples[i] <= idx < self.cumulative_samples[i + 1]:
                subject_idx = i
                break

        subject_name, _ = self.samples_info[subject_idx]
        sample_idx_in_subject = idx - self.cumulative_samples[subject_idx]

        if subject_name == self._cached_subject_name:
            X_sub, y_sub = self._cached_data
        else:
            try:
                X_sub, y_sub = load_subject_data(subject_name, self.data_path, self.label_mapping)
                self._cached_subject_name = subject_name
                self._cached_data = (X_sub, y_sub)
            except Exception as e:
                print(f"Error loading data for subject {subject_name} in getitem: {e}")
                raise e

        sample_X = X_sub[sample_idx_in_subject]
        sample_y = y_sub[sample_idx_in_subject]

        if self.transform:
            sample_X = self.transform(sample_X)

        return sample_X, sample_y
