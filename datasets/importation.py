import os
import mne
from sklearn.preprocessing import StandardScaler

def save_all_subjects_epochs_with_annotations(combined_dataset, output_dir="subjects_data", epoch_length=4, resample_freq=None):
    """
    Saves 4-second epochs with correct annotations for all subjects in the CombinedDataset,
    with optional resampling to a specified frequency.

    Args:
        combined_dataset (CombinedDataset): An instance of CombinedDataset containing the EEG data.
        output_dir (str): Directory where the .fif files will be saved.
        epoch_length (int): Length of each epoch in seconds.
        resample_freq (int or None): Target resampling frequency in Hz. If None, no resampling is applied.
    """
    # Iterate through all subjects in the CombinedDataset
    for subject_index in range(len(combined_dataset.subject_mapping)):
        subject_data = combined_dataset._get_single_subject_data(subject_index)
        subject_id = combined_dataset.subject_mapping[subject_index]  # Unique subject ID

        # Create a directory for the subject
        subject_folder = os.path.join(output_dir, subject_id)
        os.makedirs(subject_folder, exist_ok=True)

        for session_type in subject_data.keys():  # "0" for training session, "1" for test session
            for session_id, raw_data in subject_data[session_type].items():
                # Optional: Resample to the specified frequency
                if resample_freq:
                    raw_data.resample(sfreq=resample_freq, npad="auto")
                
                # Extract events and their descriptions from annotations
                events, event_id = mne.events_from_annotations(raw_data)

                # Remap event IDs with class names
                custom_mapping = {10001: 'audio', 10002: 'pain'}
                remapped_event_id = {'audio': 1, 'pain': 2}  # Class names as strings

                remapped_events = events.copy()
                for i in range(len(events)):
                    if events[i, 2] in custom_mapping:
                        remapped_events[i, 2] = remapped_event_id[custom_mapping[events[i, 2]]]

                # Create epochs with the remapped events
                tmin = 0  # Start of the epoch (in seconds)
                tmax = epoch_length  # Length of the epoch (in seconds)
                epochs = mne.Epochs(raw_data, remapped_events, event_id=remapped_event_id, tmin=tmin, tmax=tmax, baseline=None, preload=True)

                # Normalize the data
                X = epochs.get_data()
                scaler = StandardScaler()
                for i in range(X.shape[0]):
                    X[i, :, :] = scaler.fit_transform(X[i, :, :])  # Normalize per epoch

                epochs._data = X

                # Save the .fif file
                filename = f"{subject_id}_session_{session_type}_epo.fif"
                filepath = os.path.join(subject_folder, filename)
                print(f"Saving epochs for {subject_id}, session {session_type} to {filepath}")
                epochs.save(filepath, overwrite=True)
