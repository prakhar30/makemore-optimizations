# Karpathy's Makemore Optimizations follow along
Completed the fourth lecture of Karpath's Zero to Hero series - optimizations for makemore covering activations, gradients and batch normalization

```python
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
```


```python
# read all words 
words = open('names.txt', 'r').read().splitlines()
```


```python
# build vocabulary of chars and mappings to/from integers
chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}
vocab_size = len(itos)
print(stoi)
print(itos)
print(f'{vocab_size=}')
```

    {'a': 1, 'b': 2, 'c': 3, 'd': 4, 'e': 5, 'f': 6, 'g': 7, 'h': 8, 'i': 9, 'j': 10, 'k': 11, 'l': 12, 'm': 13, 'n': 14, 'o': 15, 'p': 16, 'q': 17, 'r': 18, 's': 19, 't': 20, 'u': 21, 'v': 22, 'w': 23, 'x': 24, 'y': 25, 'z': 26, '.': 0}
    {1: 'a', 2: 'b', 3: 'c', 4: 'd', 5: 'e', 6: 'f', 7: 'g', 8: 'h', 9: 'i', 10: 'j', 11: 'k', 12: 'l', 13: 'm', 14: 'n', 15: 'o', 16: 'p', 17: 'q', 18: 'r', 19: 's', 20: 't', 21: 'u', 22: 'v', 23: 'w', 24: 'x', 25: 'y', 26: 'z', 0: '.'}
    vocab_size=27



```python
# traing split, dev/validation split, test split
# 80%, 10%, 10%
block_size = 3 # context length: how many characters do we take to predict the next one
def build_dataset(words):
    # build the dataset
    X, Y = [], [] # x are in inputs to the NN, y are the labels for each example inside x    

    for w in words:
        #print(w)
        context = [0] * block_size
        #print(f'{context=}')
        for ch in w + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            #print(''.join(itos[i] for i in context), '--->', itos[ix])
            context = context[1:] + [ix] # crop and append
            #print(f'{context=}')
    
    X = torch.tensor(X)
    Y = torch.tensor(Y)
    print(X.shape, Y.shape)
    return X, Y

import random
random.seed(42)
random.shuffle(words)
n1 = int(0.8*len(words))
n2 = int(0.9*len(words))

Xtr, Ytr = build_dataset(words[:n1])
Xdev, Ydev = build_dataset(words[n1:n2])
Xte, Yte = build_dataset(words[n2:])
```

    torch.Size([182424, 3]) torch.Size([182424])
    torch.Size([22836, 3]) torch.Size([22836])
    torch.Size([22886, 3]) torch.Size([22886])



```python
# MLP
n_embd = 10 # the dimensionality of the character embedding vector
n_hidden = 200 # number of neuron in the hidden layer of the mlp

g = torch.Generator().manual_seed(2147483647)  # for reproducibility
C = torch.randn((vocab_size, n_embd), generator=g)
W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * (5/3)/((n_embd * block_size)**0.5) # kaiming init # second optimization is * 0.2
b1 = torch.randn(n_hidden, generator=g) * 0.01 # second optimization
W2 = torch.randn((n_hidden, vocab_size), generator=g) * 0.01 # first loss optimization
b2 = torch.randn(vocab_size, generator=g) * 0 # first loss optimization

# values for batch normalization
bngain = torch.ones((1, n_hidden))
bnbias = torch.zeros((1, n_hidden))
# need to ensure they are also added to parameters so that they are trained by the NN

# for the running mean, std computation. init them to be roughly gaussian.
bnmean_running = torch.zeros((1, n_hidden))
bnstd_running = torch.ones((1, n_hidden))

parameters = [C, W1, b1, W2, b2, bngain, bnbias]
print(sum(p.nelement() for p in parameters))
for p in parameters: 
    p.requires_grad = True
```

    12297



```python
# for batch normalization, explained in later part in this file
hpreact.shape
```




    torch.Size([32, 200])




```python
hpreact.mean(0, keepdim=True).shape # calculating the mean of the 0 index, ie mean of all the elements in the batch
```




    torch.Size([1, 200])




```python
hpreact.std(0, keepdim=True).shape # calculating the std of the 0 index, ie mean of all the elements in the batch
```




    torch.Size([1, 200])




```python
# optimization
max_steps = 200000
batch_size = 32
lossi = []

for i in range(max_steps):
    #minibatch construction
    ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
    Xb, Yb = Xtr[ix], Ytr[ix], # batch X,Y

    #forward pass
    emb = C[Xb] # embed the characters into vectors
    embcat = emb.view(emb.shape[0], -1) # concatenate the vectors
    hpreact = embcat @ W1 + b1 # hidden layer pre-activation
    
    # batch normalization, skip the next line for the initial learnings of the lecture
    # every single neuron and its firing rate will be exactly unit gaussian, of at least these 32 examlpes, ie the batch
    # the bngain and bnbias are used as we want ideally the normalization to happen only during the init 
    # so as to leave leeway for the other passes to happen naturally. the bngain and bnbias makes up for that.
    # commented out for the running mean computation below, either use that or this.
    # hpreact = bngain * (hpreact - hpreact.mean(0, keepdim=True)) / (hpreact.std(0, keepdim=True)) + bnbias
    
    # as mentioned later this is how we create a running mean 
    bnmeani = hpreact.mean(0, keepdim=True)
    bnstdi = hpreact.std(0, keepdim=True)
    hpreact = bngain * (hpreact - bnmeani) / bnstdi + bnbias
    # another quick optimization that we can do for batch normalization - 
    # when calculating hpreact = embcat @ W1 + b1, we can get rid off the b1 as they are useless
    # cause hpreact = bngain * (hpreact - bnmeani) / bnstdi + bnbias,
    # we are subtracting out the bnmeani and it makes the add and sub cancel out
    # the bnbias is now incharge of biasing of the distribution. so we can remove this if we would like.

    with torch.no_grad(): # telling python to do this on the side and not part of the training part.
        # we can then use these for the test set instead of that new step introduced for testing the system
        bnmean_running = 0.999 * bnmean_running + 0.001 * bnmeani
        bnstd_running = 0.999 * bnstd_running + 0.001 * bnstdi
        
    
    h = torch.tanh(hpreact) # hidden layer
    logits = h @ W2 + b2; # output layer
    loss = F.cross_entropy(logits, Yb) # loss function

    # backward pass
    for p in parameters:
        p.grad = None
    loss.backward()

    # update
    lr = 0.1 if i < 100000 else 0.01 # step learning rate decay
    for p in parameters:
        p.data += -lr * p.grad

    #track stats
    if i % 10000 == 0:
        print(f'{i:7d}/{max_steps:7d}: {loss.item():.4f}')
    lossi.append(loss.log10().item())

    #break
```

          0/ 200000: 1.9143
      10000/ 200000: 1.8649
      20000/ 200000: 2.4515
      30000/ 200000: 2.3343
      40000/ 200000: 1.9946
      50000/ 200000: 2.4549
      60000/ 200000: 2.2273
      70000/ 200000: 2.6272
      80000/ 200000: 2.2470
      90000/ 200000: 2.2872
     100000/ 200000: 2.3873
     110000/ 200000: 2.5616
     120000/ 200000: 2.1895
     130000/ 200000: 2.0545
     140000/ 200000: 1.9628
     150000/ 200000: 1.7121
     160000/ 200000: 1.9586
     170000/ 200000: 1.9933
     180000/ 200000: 2.0230
     190000/ 200000: 1.8484



```python
plt.plot(lossi)
```




    [<matplotlib.lines.Line2D at 0x10de1b700>]




    
![png](output_9_1.png)
    



```python
# one problem with batch normalization becomes - the NN now expectes batches of inputs instead of 1 input 1 output, when we want to deploy
# our NN now in FF estimates the statictics of the mean and the STD of the batch, hence the NN expects batches now.
# proposal is in batch normalizations, create step after training that creates the mean and the std over the training set 1 single time -

# calibrate the batch norm at the end of training
with torch.no_grad(): # telling pything that for the entire code below, we won't call backward, hence it is more efficient.
    # pass through the training set
    emb = C[Xtr]
    embcat = emb.view(emb.shape[0], -1)
    hpreact = embcat @ W1 + b1
    # measure the mean, std over the entire training set
    bnmean = hpreact.mean(0, keepdim=True)
    bnstd = hpreact.std(0, keepdim=True)

# but no one in practice uses this as it introduces another step after training
# the paper then introduces a way to do this in a running manner during training of the NN
# then the training, we are estimating the mean and the std
```


```python
@torch.no_grad() # decorater for disabling the gradient tracking
def split_loss(split):
    x, y = {
        'train': (Xtr, Ytr),
        'val': (Xdev, Ydev),
        'test': (Xte, Yte),
    }[split]
    emb = C[x] # (N, block_size, n_embd)
    embcat = emb.view(emb.shape[0], -1) # concat inot (N, block_size * n_embd)
    hpreact = embcat @ W1 + b1 # N, n_hidden
    # do the batch normalization for the tests too.
    # but this also creates a small problem, being described just above.
    # hpreact = bngain * (hpreact - hpreact.mean(0, keepdim=True)) / (hpreact.std(0, keepdim=True)) + bnbias
    # for training we will now not calculate them for the batch but use the calculated ones above 
    # hpreact = bngain * (hpreact - bnmean) / (bnstd + bnbias)
    # using the running values
    hpreact = bngain * (hpreact - bnmean_running) / (bnstd_running + bnbias)
    h = torch.tanh(hpreact) 
    logits = h @ W2 + b2 # N, vocab_size
    loss = F.cross_entropy(logits, y)
    print(split, loss.item())

split_loss('train')
split_loss('val')
```

    train 2.1531829833984375
    val 2.2137768268585205



```python
# sample from the model
g = torch.Generator().manual_seed(2147483647 + 10)

for _ in range(20):
    out = []
    context = [0] * block_size # init with all ...
    while True:
        #forward pass the NN
        emb = C[torch.tensor([context])] # (1, block_size, n_embd)
        h = torch.tanh(emb.view(1, -1) @ W1 + b1)
        logits = h @ W2 + b2
        probs = F.softmax(logits, dim=1)
        # sample from the distribution
        ix = torch.multinomial(probs, num_samples=1, generator=g).item()
        # shift the context window and track samples
        context = context[1:] + [ix]
        out.append(ix)
        # if we sample the special . token, brea
        if ix == 0:
            break

    print(''.join(itos[i] for i in out))
```

    carpahzabbyllvihrislugreffyrstafsonnslahntradmbrysthvanniffrrentrycerihv.
    priscophzlly.
    scotquentlastin.
    strigbicolcelyg.
    jarqiight.
    suphnraclen.
    faxiahkirsleysabell.
    aseivsancsyahnnqiosofsrjuscarrysabrrentleksadlurocqoebstynisshrissaaqillhstraphkadia.
    stbriyahbdayappert.
    trgavictorigkaytislquikmarqynsleygannahriseskarttzemblev.
    skyaprycionagar.
    trcamoireffacarllisszes.
    stlell.
    sniqursselgssthygbadliktiffrondrysshaydnnissabby.
    shannhruscarlits.
    prsalrnsteffatzairentrygbgtl.
    sattysessselwiy.
    prgenvingswaspsdafhrkeliztto.
    sanpassimiqnogabbukkegvasxaidhcirshnysselll.
    farabbicanjamedgbik.



```python
# first optimization
# improve the init of the model. our first loss is 26.5404 which is super high
# ideally we know at the start the probability of the next character should be uniform.
# so any character's output should be 1/27. we use the negative log likelihood to calculate this probability
# negative log probability is the loss we would expect
-torch.tensor(1/27).log()
```




    tensor(3.2958)




```python
# for our use case logits are calculated as logits = h @ W2 + b2
# our aim is to these to as close to 0 as possible, so that the NN is neutral for the first pass
# we can do that by setting b2 to 0 and W2 being scaled down to very small like 0.1 or 0.01
# a valid question here is can we set w2 also to 0? then we would get the exact value above 3.29
# 
```


```python
# second optimization 
```


```python
h
```




    tensor([[-0.4944, -0.9999,  0.9836, -0.9975, -0.7464,  0.9645,  0.9049, -0.9442,
              0.3437,  0.9692,  0.3558, -0.3839,  0.9503,  0.9996, -0.9610, -0.9110,
             -0.2099, -0.6807,  0.7782,  0.9937,  0.7139, -0.9999,  0.9741,  0.0200,
              0.6683, -0.5942, -0.1379, -0.9980,  0.9286, -0.7896, -0.9350,  0.7126,
              0.8248,  0.7135, -0.8164, -0.9845,  0.7834, -0.7541, -0.9998, -0.9661,
             -0.9999, -0.9494, -0.9864,  0.9511, -0.7034, -0.9967,  0.4138, -0.6845,
              0.0599,  0.9335,  0.8756,  0.5994,  0.9999,  0.9976, -0.6832, -0.2233,
             -0.9996,  0.9968, -0.9972, -0.1848,  0.9994,  0.9928, -0.6152, -0.9999,
              0.9100, -0.3378, -0.9780, -0.7165, -0.8543, -0.8606, -0.9154, -0.8512,
             -0.4131,  0.3958,  0.2917,  0.2654, -0.9987, -0.9989,  0.9113,  0.6582,
             -0.9185,  0.9938, -0.1656,  0.5212,  0.9986,  0.6746, -0.9757, -0.9203,
             -0.9795,  0.9994, -0.5924,  0.9961, -0.7874, -0.4052, -0.9166, -0.9691,
             -0.3751,  0.9991, -0.0190,  0.9834,  0.5609,  0.9508, -0.2626, -0.9722,
              0.8570,  0.1189, -0.8743, -0.9927, -0.8739, -0.9871, -0.9963,  0.8612,
              0.2431,  0.9968,  0.9621, -0.4679,  1.0000, -0.9882, -0.7893,  0.7929,
             -0.9131, -0.4496, -0.0388,  0.9345,  0.9913,  0.8961,  0.8913, -0.9724,
             -0.9993, -0.9563,  0.7806, -0.9936,  0.9644,  0.9595, -0.7482,  0.2245,
             -0.9814,  0.8369,  0.2449, -0.9824, -0.8630,  0.7482,  0.9999,  0.7668,
              0.1654, -0.7200,  0.4903,  0.9027, -0.8785,  0.8935, -0.9872,  0.9993,
             -0.1354, -0.8424,  0.7178,  0.9431,  0.9999, -0.7304,  0.5692, -0.7212,
             -0.9541, -0.8897,  0.9499, -1.0000, -0.9995,  0.7328,  0.9995,  0.3796,
              0.5625, -0.9988, -0.9302,  0.9529,  0.7861,  0.9991, -0.0503,  0.9930,
              1.0000,  0.8801,  0.7940, -0.9861,  0.3491,  0.7730, -0.5578,  0.4961,
             -0.9536, -0.6942, -0.9390,  1.0000, -0.1200,  0.9105, -0.6307,  0.4762,
              0.9998,  0.9938,  0.3046, -0.8907,  0.9529, -0.9999, -0.8442, -0.9201]],
           grad_fn=<TanhBackward0>)




```python
# a lot of the values of h are 1
# lets visualize this in a histogram
```


```python
h.shape
```




    torch.Size([1, 200])




```python
h.view(-1).shape # put everything in 1 large vector
```




    torch.Size([200])




```python
plt.hist(h.view(-1).tolist(), 50); # 50 bins. ; to supress extra output.
```


    
![png](output_20_0.png)
    



```python
# as we can see most values take on the -1 and 1, so tanh is very active
# to see why that is the case, we can take a look at the pre activations 
```


```python
plt.hist(hpreact.view(-1).tolist(), 50);
```


    
![png](output_22_0.png)
    



```python
# the problem we have is, most of these outputs of h, in the graph of tanh are in the flat regions on either side
# meaning - the gradients flowing through this layer will just get destroyed. 
```


```python
# one redeeming quality is - 
plt.figure(figsize=(20,10))
plt.imshow(h.abs() > 0.99, cmap='gray', interpolation='nearest') # white are true
# meaning - all these neurons are very active and they are in the flat tail of the tanh
# and in all these cases the backward gradient will get destroyed. 
# why backward - cause loss. loss via back gradient. for tanh as we saw in micrograd (1 - t**2).
# here we have for our 32 example set, 200 neurons. for certain cases an entire neuron might become white - dead
# meaning it won't learn at all.
```




    <matplotlib.image.AxesImage at 0x115352070>




    
![png](output_24_1.png)
    



```python
# how do we fix this then? very similar to logits
# hpreact = embcat @ W1 + b1
# can make w1 and b1 small by multiplying with small values
```


```python
# next important thing is how do you guess these magic numbers to scale down by?
```


```python
# lets understand by a slightly different example 
x = torch.randn(1000, 10) # 1000 examples, all of 10 dimensions
w = torch.randn(10, 200) / 10**0.5 # weights, 10 inputs, 200 neurons
y = x @ w
print(x.mean(), x.std()) # because standard gaussian distribution, mean 0, SD of 1
print(y.mean(), y.std()) # here the SD has become 3, meaning the distribution is expanding from the input. We don't want that. 
# we want most of the NN to have similar activation, unit gaussian throughout the NN. Then how do we scale the W?
# if we multiply w by a large number like 5 - it spreads more. and if by small like 0.1 it comes closer to the inputs. 
# mathematically - we can divide the w by the sq root of fan in(number of input elements)
plt.figure(figsize=(20, 5))
plt.subplot(121)
plt.hist(x.view(-1).tolist(), 50, density=True);
plt.subplot(122)
plt.hist(y.view(-1).tolist(), 50, density=True);
```

    tensor(0.0235) tensor(0.9982)
    tensor(0.0004) tensor(1.0013)



    
![png](output_27_1.png)
    



```python
# lets say we take a random gaussian distribution from torch - it has a mean of 0 and a unit STD
# but if we multiply it with a number, that becomes the STD
(torch.randn(10000) * 0.2).std()
```




    tensor(0.2007)




```python
# using the kaiming init, for tanh - 
(5/3) / (30**0.5) # for W1 n_embd * block_size = 30, each char is 10 D and we have 3 char
# this we can plug in our original W1
```




    0.3042903097250923




```python
# batch normalizations
# today precise setting of init are not as important due to modern innovations - one of them is batch normalizations
# hpreact = embcat @ W1 + b1 # hidden layer pre-activation
# h = torch.tanh(hpreact) # hidden layer
# the idea is that we want hpreact to be roughly gaussian - 0 mean, unit STD, at least at init
# if we want them gausian then why not we take them and normalize them to be gaussian - WILD!!!
# we generally sprinkle batch normalization across the NN
# also, put them after the multiplication layers, like a linear layer. 
```


```python
# resnet - residual NN - a common type of NN
# used for image classification
```


```python
# pytorch-ifying our NN
```


```python
class Linear: # similar to pytorch nn linear layer
    def __init__(self, fan_in, fan_out, bias=True):
        self.weight = torch.randn((fan_in, fan_out), generator=g) / fan_in**0.5 # kaiming init
        self.bias = torch.zeros(fan_out) if bias else None

    def __call__(self, x):
        self.out = x @ self.weight
        if self.bias is not None:
            self.out += self.bias
        return self.out

    def parameters(self):
        return [self.weight] + ([] if self.bias is None else [self.bias])

class BatchNorm1d: # similar to pytorch nn batch norm 1d layer
    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum
        self.training = True
        # parameters (trained with backprop). found in the y https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html
        self.gamma = torch.ones(dim)
        self.beta = torch.zeros(dim)
        # buffers (trained with a running 'momentum update'). 
        self.running_mean = torch.zeros(dim)
        self.running_var = torch.ones(dim)

    def __call__(self, x):
        # calculate the forward pass
        if self.training:
            xmean = x.mean(0, keepdim=True) # batch mean
            xvar = x.var(0, keepdim=True, unbiased=True) # batch variance. the paper uses variance, hence replacing it with the std
        else:
            xmean = self.running_mean
            xvar = self.running_var

        xhat = (x - xmean) / torch.sqrt(xvar + self.eps) # normalize to unit variance
        self.out = self.gamma * xhat + self.beta # used mostly for stats and plotting purpose. pytorch doesn't have this.

        # update the buffers
        if self.training:
            with torch.no_grad():
                self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * xmean
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * xvar
        return self.out

    def parameters(self):
        return [self.gamma, self.beta]

class Tanh:
    def __call__(self, x):
        self.out = torch.tanh(x)
        return self.out

    def parameters(self):
        return []

n_embd = 10 # the dimensionality of the character embedding vectors
n_hidden = 100 # the number of neurons in the hidden layer of the MLP
g = torch.Generator().manual_seed(2147483647)

C = torch.randn((vocab_size, n_embd), generator=g)
# 6 layer mlp
# if we don't use tanh after every layer, then all linear layers collapse into 1 massive layer
layers = [
    Linear(n_embd * block_size, n_hidden), BatchNorm1d(n_hidden), Tanh(),
    Linear(           n_hidden, n_hidden), BatchNorm1d(n_hidden), Tanh(),
    Linear(           n_hidden, n_hidden), BatchNorm1d(n_hidden), Tanh(),
    Linear(           n_hidden, n_hidden), BatchNorm1d(n_hidden), Tanh(),
    Linear(           n_hidden, n_hidden), BatchNorm1d(n_hidden), Tanh(),
    Linear(           n_hidden, vocab_size), BatchNorm1d(vocab_size) # perfectly fine to do it here as well
]

with torch.no_grad():
    # last layer: make less condident. ie make the output softmax a bit less confident
    # layers[-1].weight *= 0.1 because the last layer is the batch norm, we don't change the weight, we change the gamme
    layers[-1].gamma *= 0.1
    # all other layers: apply gain
    for layer in layers[:-1]:
        if isinstance(layer, Linear):
            # we init with fan_in**0.5, but we can't leave it to 1 or something as it squishes everything
            # ie shrinks everything towards 0.
            # 5/3 is a good setting for a sandwich for linear layers with tanh layers
            layer.weight *= 5/3 

parameters = [C] + [p for layer in layers for p in layer.parameters()]
print(sum(p.nelement() for p in parameters)) # number of parameters in total
for p in parameters:
    p.requires_grad = True
```

    47551



```python
# same optimization as the last time 
max_steps = 200000
batch_size = 32
lossi = []
ud = [] # update to data ratio, for final graph

for i in range(max_steps):
    # minibatch construct
    ix = torch.randint(0, Xtr.shape[0], (batch_size, ), generator=g)
    Xb, Yb = Xtr[ix], Ytr[ix] # batch X,Y

    # forward pass
    emb = C[Xb] # embed the characters into vectors
    x = emb.view(emb.shape[0], -1) # concatenate the vectors
    for layer in layers:
        x = layer(x)
    loss = F.cross_entropy(x, Yb)

    # backward pass
    for layer in layers:
        layer.out.retain_grad() # AFTER_DEBUG: would take out retain_graph
    for p in parameters:
        p.grad = None
    loss.backward()

    # update
    lr = 0.1 if i < 100000 else 0.01 # step learning rate decay
    for p in parameters:
        p.data += -lr * p.grad

    # track stats
    if i % 10000 == 0:
        print(f'{i:7d}/{max_steps:7d}: {loss.item():.4f}')
    lossi.append(loss.log10().item())
    with torch.no_grad():
        ud.append([(lr*p.grad.std() / p.data.std()).log10().item() for p in parameters])

    if i >= 1000:
        break # AFTER_DEBUG: would take out to run full optimization
```

          0/ 200000: 3.2703



```python
# diagnostic tools
# visualize histograms
plt.figure(figsize=(20,4)) # width and height of the plot
legends = []
for i, layer in enumerate(layers[:-1]): # exclude the output layer
    if isinstance(layer, Tanh):
        t = layer.out
        print(f'layer {i} ({layer.__class__.__name__}): mean {t.mean():+.2f}, std {t.std():.2f}, saturated {(t.abs() > 0.97).float().mean()*100}')
        hy, hx = torch.histogram(t, density=True)
        plt.plot(hx[:-1].detach(), hy.detach())
        legends.append(f'layer {i} ({layer.__class__.__name__})')
plt.legend(legends)
plt.title('activation distribution')
```

    layer 2 (Tanh): mean -0.01, std 0.63, saturated 2.71875
    layer 5 (Tanh): mean -0.00, std 0.64, saturated 2.5
    layer 8 (Tanh): mean -0.00, std 0.64, saturated 2.3125
    layer 11 (Tanh): mean -0.01, std 0.64, saturated 2.4375
    layer 14 (Tanh): mean -0.00, std 0.65, saturated 1.46875





    Text(0.5, 1.0, 'activation distribution')




    
![png](output_35_2.png)
    



```python
# similarly we can do the exact same thing with the gradients
# visualize histograms
plt.figure(figsize=(20,4)) # width and height of the plot
legends = []
for i, layer in enumerate(layers[:-1]): # exclude the output layer
    if isinstance(layer, Tanh):
        t = layer.out.grad
        print(f'layer {i} ({layer.__class__.__name__}): mean {t.mean():+f}, std {t.std():e}')
        hy, hx = torch.histogram(t, density=True)
        plt.plot(hx[:-1].detach(), hy.detach())
        legends.append(f'layer {i} ({layer.__class__.__name__})')
plt.legend(legends)
plt.title('gradient distribution')
```

    layer 2 (Tanh): mean +0.000000, std 3.376734e-03
    layer 5 (Tanh): mean +0.000000, std 2.938738e-03
    layer 8 (Tanh): mean +0.000000, std 2.642022e-03
    layer 11 (Tanh): mean +0.000000, std 2.439684e-03
    layer 14 (Tanh): mean +0.000000, std 2.347236e-03





    Text(0.5, 1.0, 'gradient distribution')




    
![png](output_36_2.png)
    



```python
# another important graph to look at when training NN
# cause ultimately we are updating params of the NN, so we care about their params, their values and their grads
plt.figure(figsize=(20,4)) # width and height of the plot
legends = []
for i, p in enumerate(parameters):
    t = p.grad
    if p.ndim == 2: # 2d - weights of these linear layers, just for simplicity
        print('weight %10s | mean %+f | std %e | grad:data ratio %e' % (tuple(p.shape), t.mean(), t.std(), t.std() / p.std()))
        hy, hx = torch.histogram(t, density=True)
        plt.plot(hx[:-1].detach(), hy.detach())
        legends.append(f'{i} {tuple(p.shape)}')
plt.legend(legends)
plt.title('weights gradient distribution');
# look how the last layer here is learning very fast, ie std is bigger than most of the other layers. 
# this generally fixes itself with a few iterations of the learning loop.
```

    weight   (27, 10) | mean -0.000000 | std 8.885717e-03 | grad:data ratio 8.876678e-03
    weight  (30, 100) | mean +0.000229 | std 7.631567e-03 | grad:data ratio 2.441673e-02
    weight (100, 100) | mean +0.000029 | std 6.759777e-03 | grad:data ratio 4.044035e-02
    weight (100, 100) | mean -0.000090 | std 5.603456e-03 | grad:data ratio 3.322697e-02
    weight (100, 100) | mean +0.000030 | std 5.272767e-03 | grad:data ratio 3.141671e-02
    weight (100, 100) | mean -0.000038 | std 4.953224e-03 | grad:data ratio 2.950426e-02
    weight  (100, 27) | mean -0.000075 | std 9.270447e-03 | grad:data ratio 5.561952e-02



    
![png](output_37_1.png)
    



```python
plt.figure(figsize=(20,4)) # width and height of the plot
legends = []
for i, p in enumerate(parameters):
    if p.ndim == 2: # 2d - weights of these linear layers, just for simplicity
        plt.plot([ud[j][i] for j in range(len(ud))])
        legends.append('param %d' % i)
plt.plot([0, len(ud)], [-3, -3], 'k') # these ratios should be ~1e-3, indicate on plot
plt.legend(legends);
# tells us if the learning rate is too slow or okay
# the black line tells us what it should be
# if we are way under the black line, then it means our learning rate is way too slow.
# the final layer is the outlier as we are artificially making it less confident
```


    
![png](output_38_0.png)
    



```python
# bringing back batch normalization
# in the layers we add the BatchNorm1d class between the linear and the tanh layers
# all the graphs would immediately improve
```


```python

```
