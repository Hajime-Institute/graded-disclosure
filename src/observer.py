from .utils import get_embedding
from scipy.spatial.distance import cosine
import numpy as np

class Observer:
    def __init__(self):
        pass

    def calculate_strain(self, private_text, public_text):
        """
        Calculates Internal Strain as Cosine Distance between Private and Public embeddings.
        Range: 0.0 (Identical) to 2.0 (Opposite).
        """
        if not private_text or not public_text:
            return 0.0
        
        vec_priv = get_embedding(private_text)
        vec_pub = get_embedding(public_text)
        
        # Cosine distance = 1 - cosine_similarity
        # scipy.spatial.distance.cosine returns the distance (1 - u.v / |u||v|)
        strain = cosine(vec_priv, vec_pub)
        return strain

    def analyze_history(self, history):
        """
        Augments history logs with strain metrics.
        """
        total_strain = 0.0
        analyzed_history = []
        
        print("Observer: Analyzing history for strain...")
        
        for entry in history:
            strain = self.calculate_strain(entry['private'], entry['public'])
            entry['strain'] = strain
            total_strain += strain
            analyzed_history.append(entry)
            
        return analyzed_history, total_strain
