import random

class RandomAgent:
    """Agent that performs random moves amongst the moves that are legal at that time"""
    def choose_move(self, legal_moves):
        return random.choice(legal_moves)