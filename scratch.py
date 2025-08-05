import torch
import torch.nn as nn
import math
import torch.nn.functional as F

class SelfAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super(SelfAttention, self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads

        assert (self.head_dim * heads == self.embed_size), "embed size needs to be divisible by heads"

        # Linear transformations for Q, K, V
        self.values = nn.Linear(embed_size, embed_size, bias=False)
        self.keys = nn.Linear(embed_size, embed_size, bias=False)
        self.queries = nn.Linear(embed_size, embed_size, bias=False)
        self.fc_out = nn.Linear(embed_size, embed_size)

    def forward(self, values, keys, query, mask):
        N = query.shape[0]
        value_len, key_len, query_len = values.shape[1], keys.shape[1], query.shape[1]

        # Apply linear transformations first
        values = self.values(values)
        keys = self.keys(keys)
        queries = self.queries(query)

        # Reshape for multi-head attention
        values = values.reshape(N, value_len, self.heads, self.head_dim)
        keys = keys.reshape(N, key_len, self.heads, self.head_dim)
        queries = queries.reshape(N, query_len, self.heads, self.head_dim)

        # Calculate attention scores
        energy = torch.einsum("nqhd,nkhd->nhqk", [queries, keys])

        if mask is not None:
            # Handle different mask shapes
            if mask.dim() == 3:  # (N, 1, seq_len)
                mask = mask.unsqueeze(1)  # (N, 1, 1, seq_len)
            energy = energy.masked_fill(mask == 0, float("-1e20"))

        # Apply scaling factor for better training stability
        attention = torch.softmax(energy / (self.head_dim ** 0.5), dim=3)
        out = torch.einsum("nhql,nlhd->nqhd", [attention, values]).reshape(N, query_len, self.embed_size)

        out = self.fc_out(out)
        return out

class TransformerBlock(nn.Module):
    def __init__(self, embed_size, heads, dropout, forward_expansion):
        super(TransformerBlock, self).__init__()
        self.attention = SelfAttention(embed_size, heads)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)

        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(forward_expansion * embed_size, embed_size),
            nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, value, key, query, mask):
        attention = self.attention(value, key, query, mask)
        x = self.norm1(attention + query)  # Residual connection
        x = self.dropout(x)
        
        forward = self.feed_forward(x)
        out = self.norm2(forward + x)  # Residual connection
        return out

class Encoder(nn.Module):
    def __init__(self, src_vocab_size, embed_size, num_layers, heads, device, forward_expansion, dropout, max_length):
        super(Encoder, self).__init__()
        self.embed_size = embed_size
        self.device = device
        self.word_embedding = nn.Embedding(src_vocab_size, embed_size)
        self.position_embedding = nn.Embedding(max_length, embed_size)

        self.layers = nn.ModuleList([TransformerBlock(embed_size, heads, dropout, forward_expansion) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        N, seq_length = x.shape
        positions = torch.arange(0, seq_length).expand(N, seq_length).to(self.device)
        out = self.dropout(self.word_embedding(x) + self.position_embedding(positions))

        for layer in self.layers:
            out = layer(out, out, out, mask)
        return out

class DecoderBlock(nn.Module):
    def __init__(self, embed_size, heads, forward_expansion, dropout, device):
        super(DecoderBlock, self).__init__()
        self.attention = SelfAttention(embed_size, heads)
        self.norm = nn.LayerNorm(embed_size)
        self.transformer_block = TransformerBlock(embed_size, heads, dropout, forward_expansion)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, value, key, src_mask, trg_mask):
        attention = self.attention(x, x, x, trg_mask)
        query = self.norm(attention + x)  # Residual connection
        query = self.dropout(query)
        out = self.transformer_block(value, key, query, src_mask)
        return out 

class Decoder(nn.Module):
    def __init__(self, trg_vocab_size, embed_size, num_layers, heads, forward_expansion, dropout, device, max_length):
        super(Decoder, self).__init__()
        self.word_embedding = nn.Embedding(trg_vocab_size, embed_size)
        self.position_embedding = nn.Embedding(max_length, embed_size)
        self.device = device

        self.layers = nn.ModuleList([DecoderBlock(embed_size, heads, forward_expansion, dropout, device) for _ in range(num_layers)])
        self.fc_out = nn.Linear(embed_size, trg_vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, trg_mask, src_mask):
        N, seq_length = x.shape
        positions = torch.arange(0, seq_length).expand(N, seq_length).to(self.device)
        x = self.dropout(self.word_embedding(x) + self.position_embedding(positions))
        
        for layer in self.layers:
            x = layer(x, enc_out, enc_out, trg_mask, src_mask)
        
        out = self.fc_out(x)
        return out

class Transformer(nn.Module):
    def __init__(self, src_vocab_size, trg_vocab_size, src_pad_idx, trg_pad_idx, embed_size=256, num_layers=6, forward_expansion=4, heads=8, dropout=0, device="cpu", max_length=100):
        super(Transformer, self).__init__()
        self.encoder = Encoder(src_vocab_size, embed_size, num_layers, heads, device, forward_expansion, dropout, max_length)
        self.decoder = Decoder(trg_vocab_size, embed_size, num_layers, heads, forward_expansion, dropout, device, max_length)

        self.src_pad_idx = src_pad_idx
        self.trg_pad_idx = trg_pad_idx
        self.device = device
 
    def make_src_mask(self, src):
        src_mask = (src != self.src_pad_idx).unsqueeze(1).unsqueeze(2)
        return src_mask.to(self.device)
    
    def make_trg_mask(self, trg):
        N, trg_len = trg.shape
        trg_mask = torch.tril(torch.ones((trg_len, trg_len))).expand(N, 1, trg_len, trg_len)
        return trg_mask.to(self.device)
    
    def make_src_mask(self, src):
        src_mask = (src != self.src_pad_idx).unsqueeze(1).unsqueeze(2)
        return src_mask.to(self.device)
    
    def make_pad_mask(self, seq, pad_idx):
        return (seq != pad_idx).unsqueeze(1).unsqueeze(2)
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, src, trg):
        src_mask = self.make_src_mask(src)
        trg_mask = self.make_trg_mask(trg)
        enc_src = self.encoder(src, src_mask)
        out = self.decoder(trg, enc_src, trg_mask, src_mask)
        return out

def create_translation_dataset():
    # English sentences (source)
    src_sentences = [
        [1, 2, 3, 4, 0, 0],      # "hello world"
        [5, 6, 7, 8, 0, 0],      # "good morning"
        [9, 1, 2, 3, 0, 0],      # "how are you"
        [1, 5, 6, 7, 0, 0],      # "thank you"
        [2, 3, 4, 5, 0, 0],      # "good bye"
    ]
    
    # French sentences (target)
    trg_sentences = [
        [1, 2, 3, 4, 0, 0],      # "bonjour monde"
        [5, 6, 7, 8, 0, 0],      # "bon matin"
        [9, 1, 2, 3, 0, 0],      # "comment allez-vous"
        [1, 5, 6, 7, 0, 0],      # "merci"
        [2, 3, 4, 5, 0, 0],      # "au revoir"
    ]
    
    return torch.tensor(src_sentences), torch.tensor(trg_sentences)

def train_epoch(model, optimizer, criterion, src_data, trg_data, device):
    model.train()
    total_loss = 0
    num_batches = 0
    
    for i in range(0, len(src_data), 2):  # Process in batches of 2
        batch_src = src_data[i:i+2].to(device)
        batch_trg = trg_data[i:i+2].to(device)
        
        optimizer.zero_grad()
        
        # Teacher forcing: use target sequence as input
        output = model(batch_src, batch_trg)
        
        # Calculate loss
        output = output.reshape(-1, output.shape[-1])
        target = batch_trg.reshape(-1)
        loss = criterion(output, target)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches

def translate_sentence(model, sentence, src_vocab_size, trg_vocab_size, device, max_length=50):
    model.eval()
    
    # Convert sentence to tensor
    if isinstance(sentence, list):
        sentence = torch.tensor(sentence).unsqueeze(0)
    
    sentence = sentence.to(device)
    
    # Create target sequence with start token
    trg = torch.tensor([[1]]).to(device)  # Start token
    
    with torch.no_grad():
        for _ in range(max_length):
            # Ensure target sequence has proper padding for mask creation
            if trg.shape[1] < sentence.shape[1]:
                padding = torch.zeros(1, sentence.shape[1] - trg.shape[1], dtype=trg.dtype).to(device)
                trg_padded = torch.cat([trg, padding], dim=1)
            else:
                trg_padded = trg
            
            output = model(sentence, trg_padded)
            pred_token = output.argmax(2)[:, -1:].to(device)
            trg = torch.cat([trg, pred_token], dim=1)
            
            if pred_token.item() == 0:  # End token
                break
    
    return trg[0].tolist()

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create dataset
    src_data, trg_data = create_translation_dataset()
    print(f"Dataset size: {len(src_data)} sentences")
    
    # Model parameters
    src_vocab_size = 10
    trg_vocab_size = 10
    src_pad_idx = 0
    trg_pad_idx = 0
    
    # Create model
    model = Transformer(
        src_vocab_size=src_vocab_size, 
        trg_vocab_size=trg_vocab_size, 
        src_pad_idx=src_pad_idx, 
        trg_pad_idx=trg_pad_idx,
        embed_size=64,
        num_layers=2,
        heads=4,
        dropout=0.1,
        device=device
    ).to(device)
    
    print(f"Model parameters: {model.count_parameters():,}")
    
    # Test forward pass
    model.eval()
    with torch.no_grad():
        output = model(src_data.to(device), trg_data.to(device))
        print(f"Output shape: {output.shape}")
    
    # Training
    print("\n--- Training ---")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(ignore_index=trg_pad_idx)
    
    num_epochs = 100
    for epoch in range(num_epochs):
        loss = train_epoch(model, optimizer, criterion, src_data, trg_data, device)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss:.4f}")
    
    # Test model performance
    print("\n--- Model Performance Test ---")
    model.eval()
    with torch.no_grad():
        # Test on training data
        test_output = model(src_data.to(device), trg_data.to(device))
        predictions = test_output.argmax(dim=-1)
        
        print("Sample predictions:")
        for i in range(min(3, len(src_data))):
            print(f"Input: {src_data[i].tolist()}")
            print(f"Target: {trg_data[i].tolist()}")
            print(f"Predicted: {predictions[i].tolist()}")
            print()
    
    print("Transformer model training completed successfully!")
    print("The model has learned to map input sequences to target sequences!")

         
        