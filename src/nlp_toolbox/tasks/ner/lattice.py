"""Bidirectional lattice LSTM with word paths and character-level states."""

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


class LatticeDirection(nn.Module):
    def __init__(self, char_dim, word_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.char_gates = nn.Linear(char_dim + hidden_dim, hidden_dim * 4)
        self.word_gates = nn.Linear(word_dim + hidden_dim, hidden_dim * 3)
        self.merge_gate = nn.Linear(char_dim + hidden_dim, hidden_dim)

    def forward(self, characters, word_embeddings, incoming):
        hidden = cell = characters.new_zeros(self.hidden_dim)
        hidden_states, cell_states = [], []
        for char, paths in zip(characters, incoming):
            write, read, keep, candidate = self.char_gates(torch.cat((char, hidden))).chunk(4)
            char_write = write.sigmoid()
            char_candidate = candidate.tanh()
            if paths:
                starts, words = zip(*paths)
                start_hidden = torch.stack([hidden_states[start] for start in starts])
                start_cells = torch.stack([cell_states[start] for start in starts])
                embeddings = word_embeddings[list(words)]
                word_write, word_keep, word_candidate = self.word_gates(
                    torch.cat((embeddings, start_hidden), dim=-1)
                ).chunk(3, dim=-1)
                word_cells = word_keep.sigmoid() * start_cells + word_write.sigmoid() * word_candidate.tanh()
                word_merge = self.merge_gate(
                    torch.cat((char.expand(len(paths), -1), word_cells), dim=-1)
                ).sigmoid()
                weights = torch.cat((char_write.unsqueeze(0), word_merge)).softmax(dim=0)
                proposals = torch.cat((char_candidate.unsqueeze(0), word_cells))
                cell = (weights * proposals).sum(dim=0)
            else:
                cell = keep.sigmoid() * cell + char_write * char_candidate
            hidden = read.sigmoid() * cell.tanh()
            hidden_states.append(hidden)
            cell_states.append(cell)
        return torch.stack(hidden_states)


class LatticeBiLSTM(nn.Module):
    def __init__(self, char_dim, word_dim, hidden_dim):
        super().__init__()
        self.left_to_right = LatticeDirection(char_dim, word_dim, hidden_dim)
        self.right_to_left = LatticeDirection(char_dim, word_dim, hidden_dim)

    def forward(self, batch, word_embeddings, lattices):
        sequences = []
        for characters, (length, matches) in zip(batch, lattices):
            characters = characters[:length]
            forward_paths = [[] for _ in range(length)]
            backward_paths = [[] for _ in range(length)]
            for start, end, word_id in matches:
                forward_paths[end - 1].append((start, word_id))
                backward_paths[length - start - 1].append((length - end, word_id))
            forward = self.left_to_right(characters, word_embeddings, forward_paths)
            backward = self.right_to_left(characters.flip(0), word_embeddings, backward_paths).flip(0)
            sequences.append(torch.cat((forward, backward), dim=-1))
        return pad_sequence(sequences, batch_first=True)
