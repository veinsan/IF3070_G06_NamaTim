"""Shared save/load for every from-scratch model in src/models/ (NumPy and the standard library only).

Same mechanism as SaveLoadMixin in src/kaggle/models.py: the fitted attributes in __dict__ are pickled.
A subclass only needs plain attributes (NumPy arrays, numbers, lists, dicts) for this to work.
"""
import pickle


class SaveLoadMixin:
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path):
        # pickle runs code on load: only load files this project wrote
        obj = cls.__new__(cls)
        with open(path, "rb") as f:
            obj.__dict__.update(pickle.load(f))
        return obj
