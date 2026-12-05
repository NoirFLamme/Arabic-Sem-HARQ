from math import comb


def request_rank(flags, ones):
    """Lexicographic rank among length-N masks with K ones."""
    width = len(flags)
    ways = comb(width, ones)
    rank = 0
    for flag in flags:
        zero = ways * (width - ones) // width
        if flag:
            rank += zero
            ways -= zero
            ones -= 1
        else:
            ways = zero
        width -= 1
    return rank


def request_unrank(width, ones, rank):
    ways = comb(width, ones)
    if not 0 <= rank < ways:
        raise ValueError('Invalid subset rank')
    flags = []
    while width:
        zero = ways * (width - ones) // width
        flag = rank >= zero
        flags.append(flag)
        if flag:
            rank -= zero
            ways -= zero
            ones -= 1
        else:
            ways = zero
        width -= 1
    return flags


def pack_request(request, attempted):
    """Use attempted coordinates in order, shared from the send history."""
    if len(request) != len(attempted) or any(r and not a for r,a in zip(request,attempted)):
        raise ValueError('Repair mask contains an unattempted coordinate')
    flags = [r for r,a in zip(request,attempted) if a]
    n = len(flags)
    k = sum(flags)
    count_width = n.bit_length()
    rank_width = (comb(n, k) - 1).bit_length()
    if count_width + rank_width >= n:
        return '0' + ''.join('1' if flag else '0' for flag in flags)
    rank = request_rank(flags, k)
    return '1' + format(k, f'0{count_width}b') + (format(rank, f'0{rank_width}b') if rank_width else '')


def unpack_request(bits, attempted):
    if not bits or set(bits) - {'0','1'}:
        raise ValueError('Invalid request payload')
    n = sum(attempted)
    if bits[0] == '0':
        if len(bits) != n+1:
            raise ValueError('Incorrect raw mask width')
        flags = [bit == '1' for bit in bits[1:]]
    else:
        count_width = n.bit_length()
        if not count_width or len(bits) < 1+count_width:
            raise ValueError('Missing subset count')
        k = int(bits[1:1+count_width], 2)
        if k > n:
            raise ValueError('Invalid subset count')
        rank_width = (comb(n, k) - 1).bit_length()
        tail = bits[1+count_width:]
        if len(tail) != rank_width:
            raise ValueError('Incorrect subset rank width')
        flags = request_unrank(n, k, int(tail, 2) if tail else 0)
    it = iter(flags)
    return [next(it) if a else False for a in attempted]
