from moabb.datasets.base import BaseDataset
import os
import mne
import numpy as np


# Create a dataset class
class PainInstitutionADataset(BaseDataset):
    """Load data from the pain institution_A dataset"""

    def __init__(
        self,
        path,
        task_dict,
        events=None,
        epochs_length=4,
        notch_filter=False,
        average_reref=False,
        keep_eeg_only=True,
        subject_list=None,
    ):
        """_summary_

        Args:
            path (path): root of the BIDS dataset
            task_dict (_type_): tasks to include in the dataset as keys and the
                corresponding event id and event description as values
                Example (to include all tasks and classify pain vs audio):
                            {"auditory": [1, "audio"], "auditoryrate": [1, "audio"],
                            "thermal": [2, "pain"], "thermalrate": [2, "pain"]}
                Example (to include all tasks and classify active vs passive):
                            {"auditoryrate": [1, "active"], "auditory": [2, "passive"],
                            "thermalrate": [1, "active"], "thermal": [2, "passive"]}
            events (_type_, optional): Dict for the decsription of the events. e.g. {"audio": 1, "pain": 2}. Defaults to None.
            epochs_length (int, optional): length of the fixed epochs Defaults to 2.
            notch_filter (bool, optional): whether to notch out the line noise when loading. Defaults to False.
            average_reref (bool, optional): whether to rereference to average when loading. Defaults to True.
        """
        if subject_list is None:
            subject_list = [s for s in list(range(3, 47 + 1)) if s not in [10, 35]]
        super().__init__(
            subjects=subject_list,
            sessions_per_subject=2,  # 2 sessions per subject
            events=events,
            code="PainInstitutionADataset",
            interval=(0, epochs_length),
            paradigm="rest",
        )
        self.task_dict = task_dict
        self.sfreq = 500
        self.fps = 60
        self.n_channels = 64
        self.epochs_length = epochs_length
        self.path = path
        self.epochs_length = epochs_length
        self.paradigm = "rstate"
        self.events = events
        self.average_reref = average_reref
        self.notch_filter = notch_filter
        self.keep_eeg_only = keep_eeg_only

    def _get_single_subject_data(
        self,
        subject,
    ):
        """Return the data of a single subject according to the task_dict
        specified in the init method."""

        if len(list(self.task_dict.keys())) == 1:
            task = [list(self.task_dict.keys())[0]]
        else:
            task = list(self.task_dict.keys())

        #raws = []
        raws = {1: [], 2: []}
        for t in task:
            if t not in self.task_dict.keys():
                raise ValueError("task not in task_dict")

            file_path_list = self.data_path(subject, t, path=self.path)[0]

            raw = mne.io.read_raw_brainvision(
                file_path_list,
                eog=["VEOG", "HEOG"],
                misc=["audio_rating", "pain_rating", "stim"],
            )

            # Create fixed length events
            events = mne.make_fixed_length_events(
                raw, id=self.task_dict[t][0], duration=self.epochs_length
            )

            annotations = mne.annotations_from_events(
                events,
                sfreq=raw.info["sfreq"],
                event_desc={self.task_dict[t][0]: self.task_dict[t][1]},
            )

            # Update raw with new annotations
            raw.set_annotations(annotations)
            
            #raws.append(raw.copy())
            if t == "auditoryrate" or t == "thermalrate":
                raws[1].append(raw.copy())
            elif t == "auditory" or t == "thermal":
                raws[2].append(raw.copy())

        # Concatenate all tasks
        #raw = mne.concatenate_raws(raws).load_data()
        for key in raws.keys():
            if len(raws[key]) > 1:
                raws[key] = mne.concatenate_raws(raws[key]).load_data()
            elif len(raws[key]) == 1:
                raws[key] = raws[key][0].load_data(prelaod=True)
        
          
        # Appliquer les transformations à chaque objet Raw dans raws[1] et raws[2]
        for key in [1, 2]:  # Parcourir les clés 1 et 2
            raw = raws[key]  # Récupérer l'objet raw actuel
            # Si l'option keep_eeg_only est activée, ne garder que les canaux EEG
            if self.keep_eeg_only:
                raw = raw.pick(["eeg"])
            else:
                print("Warning: Non EEG channels included in the data")  # Avertissement pour les canaux non EEG

            # Si l'option average_reref est activée, appliquer une référence moyenne pour les canaux EEG
            if self.average_reref:
                raw = raw.set_eeg_reference(ref_channels="average", verbose=False)

            # Si l'option notch_filter est activée, appliquer un filtre Notch pour enlever les artéfacts électriques
            if self.notch_filter:
                raw.notch_filter(np.arange(60, 241, 60), verbose=False)

            # Mettre à jour l'objet modifié dans la liste
            raws[key]= raw  # Mettre à jour l'objet raw dans la liste

        # sessions = {}
        # sessions["0"] = {}
        # sessions["0"]["0"] = {}

        sessions = {
            "0": {
                "0": raws[1]  # Groupe d'entraînement
                },
            "1": {
                "0": raws[2]  # Groupe de test
                }
                }

    
        return sessions

    def data_path(
        self,
        subject,
        task,
        path=None,
        force_update=False,
        update_path=None,
        verbose=None,
    ):
        """Return the data paths of a single subject."""
        if subject not in self.subject_list:
            raise (ValueError("Invalid subject number"))

        subject_paths = []

        # check if has to unzip

        subject_paths.append(
            os.path.join(
                path,
                "sub-{:s}/eeg/sub-{:s}_task-{:s}_eeg.vhdr".format(
                    str(subject).zfill(3), str(subject).zfill(3), task
                ),
            )
        )

        return subject_paths


# Create a dataset class
class PainInstitutionBDataset(BaseDataset):
    """Load data from the pain institution B dataset"""

    def __init__(
        self,
        path,
        task_dict,
        events=None,
        epochs_length=2,
        notch_filter=False,
        average_reref=False,
        keep_eeg_only=True,
        subject_list=None,
    ):
        """_summary_

        Args:
            path (path): root of the BIDS dataset
            task_dict (_type_): tasks to include in the dataset as keys and the
                corresponding event id and event description as values
                Example (to include all tasks and classify pain vs audio):
                            {"audioactive": [1, "audio"], "audiopassive": [1, "audio"],
                            "thermalactive": [1, "pain"], "thermalpassive": [1, "pain"]}
                Example (to include all tasks and classify active vs passive):
                            {"audioactive": [1, "acive"], "audiopassive": [2, "passive"],
                            "thermalactive": [1, "active"], "thermalpassive": [2, "passive"]}
            events (_type_, optional): Dict for the decsription of the events. e.g. {"audio": 1, "pain": 2}. Defaults to None.
            epochs_length (int, optional): length of the fixed epochs Defaults to 2.
            notch_filter (bool, optional): whether to notch out the line noise when loading. Defaults to False.
            average_reref (bool, optional): whether to rereference to average when loading. Defaults to False.
            drop_rate_chans (bool, optional): whether to drop the rating channels when loading. Defaults to True.
            subject_list (list, optional): list of subjects to include in the dataset. If None, return all. Defaults to None.
        """
        if subject_list is None:
            subject_list = [
                s for s in list(range(2, 38 + 1)) if s not in [18, 20, 29, 36]
            ]

        super().__init__(
            subjects=subject_list,
            sessions_per_subject=2,
            events=events,
            code="PainInstitutionBDataset",
            interval=(0, epochs_length),
            paradigm="rest",
        )
        self.task_dict = task_dict
        self.sfreq = 500 ######### 1000
        self.n_channels = 64 ####### 65
        self.epochs_length = epochs_length
        self.path = path
        self.epochs_length = epochs_length
        self.paradigm = "rstate"
        self.events = events
        self.average_reref = average_reref
        self.notch_filter = notch_filter
        self.keep_eeg_only = keep_eeg_only

    def _get_single_subject_data(
        self,
        subject,
    ):
        """Return the data of a single subject according to the task_dict
        specified in the init method."""

        if len(list(self.task_dict.keys())) == 1:
            task = [list(self.task_dict.keys())[0]]
        else:
            task = list(self.task_dict.keys())

        raws = {1: [], 2: []}
        for t in task:
            if t not in self.task_dict.keys():
                raise ValueError("task not in task_dict")

            file_path_list = self.data_path(subject, t, path=self.path)[0]

            raw = mne.io.read_raw_brainvision(
                file_path_list,
                misc=["stim", "rating", "temp"],
            )
            raw.drop_channels(['Iz'])
            raw = raw.resample(sfreq=500)

            # Create fixed length events
            events = mne.make_fixed_length_events(
                raw, id=self.task_dict[t][0], duration=self.epochs_length
            )

            annotations = mne.annotations_from_events(
                events,
                sfreq=raw.info["sfreq"],
                event_desc={self.task_dict[t][0]: self.task_dict[t][1]},
            )

            # Update raw with new annotations
            raw.set_annotations(annotations)
            
            #raws.append(raw.copy())
            if t == "audioactive" or t == "thermalactive":
                raws[1].append(raw.copy())
            elif t == "audiopassive" or t == "thermalpassive":
                raws[2].append(raw.copy())

        # Concatenate all tasks
        #raw = mne.concatenate_raws(raws).load_data()
        for key in raws.keys():
            if len(raws[key]) > 1:
                raws[key] = mne.concatenate_raws(raws[key]).load_data()
            elif len(raws[key]) == 1:
                raws[key] = raws[key][0].load_data(prelaod=True)
        
          
        # Appliquer les transformations à chaque objet Raw dans raws[1] et raws[2]
        for key in [1, 2]:  # Parcourir les clés 1 et 2
            raw = raws[key]  # Récupérer l'objet raw actuel
            # Si l'option keep_eeg_only est activée, ne garder que les canaux EEG
            if self.keep_eeg_only:
                raw = raw.pick(["eeg"])
            else:
                print("Warning: Non EEG channels included in the data")  # Avertissement pour les canaux non EEG

            # Si l'option average_reref est activée, appliquer une référence moyenne pour les canaux EEG
            if self.average_reref:
                raw = raw.set_eeg_reference(ref_channels="average", verbose=False)
            else:
                raw.drop_channels(
                    ["FCz"]
            ) 

            # Si l'option notch_filter est activée, appliquer un filtre Notch pour enlever les artéfacts électriques
            if self.notch_filter:
                raw.notch_filter(np.arange(60, 241, 60), verbose=False)

            # Mettre à jour l'objet modifié dans la liste
            raws[key]= raw  # Mettre à jour l'objet raw dans la liste


        sessions = {
            "0": {
                "0": raws[1]  # Groupe d'entraînement
                },
            "1": {
                "0": raws[2]  # Groupe de test
                }
                }

    
        return sessions

    def data_path(
        self,
        subject,
        task,
        path=None,
        force_update=False,
        update_path=None,
        verbose=None,
    ):
        """Return the data paths of a single subject."""
        if subject not in self.subject_list:
            raise (ValueError("Invalid subject number"))

        subject_paths = []

        # check if has to unzip

        subject_paths.append(
            os.path.join(
                path,
                "sub-{:s}/eeg/sub-{:s}_task-{:s}_eeg.vhdr".format(
                    str(subject).zfill(3), str(subject).zfill(3), task
                ),
            )
        )

        return subject_paths


class CombinedDataset(BaseDataset):
    """Load and combine data from the Pain institutionA and Pain institutionB datasets"""

    def __init__(
        self,
        path_institution_A,
        path_institution_B,
        task_dict_institution_A,
        task_dict_institution_B,
        events=None,
        epochs_length=4,
        notch_filter=False,
        average_reref=False,
        keep_eeg_only=True,
        subject_list_institution_A=None,
        subject_list_institution_B=None,
    ):
        """
        Args:
            path_institution_A (str): Path to the institution_A dataset
            path_institution_B (str): Path to the institution_A dataset
            task_dict_institution_A (dict): Dictionary of tasks for institution_A dataset
            task_dict_institution_B (dict): Dictionary of tasks for institution_A dataset
            events (dict, optional): Dictionary for the event descriptions.
            epochs_length (int, optional): Length of fixed epochs. Defaults to 2.
            notch_filter (bool, optional): Apply notch filter to remove line noise.
            average_reref (bool, optional): Apply average rereference.
            keep_eeg_only (bool, optional): Keep only EEG channels.
            subject_list_institution_A (list, optional): List of subjects in institution A dataset.
            subject_list_institution_B (list, optional): List of subjects in institution B dataset.
        """
        
        # Initialise les listes de sujets avec des préfixes uniques
        if subject_list_institution_A is None:
            subject_list_institution_A = [f"institution_A_{s}" for s in range(3, 48) if s not in [10, 35]]
        
        if subject_list_institution_B is None:
            subject_list_institution_B = [f"institution_B_{s}" for s in range(2, 74 + 1) if s not in [18, 20, 29, 36, 49, 54, 63, 71]]
        
        self.subject_mapping = {i: subj for i, subj in enumerate(subject_list_institution_A + subject_list_institution_B)}

        super().__init__(
            subjects=list(self.subject_mapping.keys()),
            sessions_per_subject=2,
            events=events,
            code="CombinedDataset",
            interval=(0, epochs_length),
            paradigm="rest",
        )
        
        # Attributs de chemin et configuration
        self.path_institution_A = path_institution_A
        self.path_institution_B = path_institution_B
        self.task_dict_institution_A = task_dict_institution_A
        self.task_dict_institution_B = task_dict_institution_B
        self.events = events
        self.sfreq = 500 
        self.n_channels = 64
        self.paradigm = "rstate"
        self.average_reref = average_reref
        self.notch_filter = notch_filter
        self.keep_eeg_only = keep_eeg_only
        self.subject_list_institution_A = subject_list_institution_A
        self.subject_list_institution_B = subject_list_institution_B
        self.epochs_length = epochs_length

    def _get_single_subject_data(self, subject):
        """Return the data for a single subject from either institution_A or institution_B dataset."""

        subject_id_prefixed = self.subject_mapping[subject]

        # Vérifie si le sujet est dans institution_A ou institution_B en utilisant le préfixe
        if subject_id_prefixed.startswith("institution_A_"):
            dataset_name = "0_institution_A"
            dataset_path = self.path_institution_A
            task_dict = self.task_dict_institution_A
            subject_num = subject_id_prefixed.replace("institution_A_", "")

        elif subject_id_prefixed.startswith("institution_B_"):
            dataset_name = "1_institution_B"
            dataset_path = self.path_institution_B
            task_dict = self.task_dict_institution_B
            subject_num = subject_id_prefixed.replace("institution_B_", "")
        else:
            raise ValueError("Subject not found in either institution A or institution B dataset lists")

        subject_id = f"{dataset_name}sub{subject_num.zfill(3)}"
        print(f"Loading data for {subject_id}")

        raws = {1: [], 2: []}
        for t in task_dict.keys():
            if t not in task_dict:
                raise ValueError("Task not in task_dict")

            # Récupérer le chemin du fichier pour le sujet et la tâche actuels
            file_path_list = self.data_path(subject_num, t, path=dataset_path)[0]

            if not os.path.exists(file_path_list):
                print(f"File not found: {file_path_list}")
                continue

            raw = mne.io.read_raw_brainvision(
                file_path_list,
                eog=["VEOG", "HEOG"],
                misc=["audio_rating", "pain_rating", "stim", "rating", "temp", "ECG", "GSR"],
            )

            events = mne.make_fixed_length_events(
                raw, id=task_dict[t][0], duration=self.epochs_length
            )

            annotations = mne.annotations_from_events(
                events,
                sfreq=raw.info["sfreq"],
                event_desc={task_dict[t][0]: task_dict[t][1]},
            )
            raw.set_annotations(annotations)

            if "Iz" in raw.ch_names:
                raw.drop_channels(["Iz"])  # Drop Iz if present
                
            raw = raw.resample(sfreq=500)

            if t in ["auditoryrate", "thermalrate", "audioactive", "thermalactive"]:
                raws[1].append(raw.copy())
            elif t in ["auditory", "thermal", "audiopassive", "thermalpassive"]:
                raws[2].append(raw.copy())

        for key in raws.keys():
            if len(raws[key]) > 1:
                raws[key] = mne.concatenate_raws(raws[key]).load_data()
            elif len(raws[key]) == 1:
                raws[key] = raws[key][0].load_data(preload=True)

            raw = raws[key]
            if self.keep_eeg_only:
                raw.pick(["eeg"])
            if self.average_reref:
                raw.set_eeg_reference(ref_channels="average", verbose=False)
            if self.notch_filter:
                raw.filter(l_freq=1., h_freq=100., fir_design='firwin', verbose=False)
                raw.notch_filter(np.arange(60, 241, 60), verbose=False)

            raws[key] = raw

        return {
            "0": {subject_id: raws[1]},
            "1": {subject_id: raws[2]},
        }

    def data_path(
        self,
        subject,
        task,
        path=None,
        force_update=False,
        update_path=None,
        verbose=None,
    ):
        """Return the data path for a single subject."""
        return [
            os.path.join(
                path,
                f"sub-{str(subject).zfill(3)}/eeg/sub-{str(subject).zfill(3)}_task-{task}_eeg.vhdr"
            )
        ]











