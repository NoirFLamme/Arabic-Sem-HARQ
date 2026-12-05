"""Receiver-driven stop-and-wait control, independent of models and references.

The receiver knows a 32-bit CRC sent once over an assumed reliable control
channel. It does not receive the reference text or a reference quality score.
CRC is an error detector, not a semantic metric or a cryptographic guarantee.
"""
import zlib

SCHEDULES = {-6: (16, 32, 52), 0: (4, 8, 14), 6: (1, 2, 4)}


def text_crc(text):
    return zlib.crc32(text.encode('utf-8')) & 0xffffffff


def frame_schedule(snr_db, max_rounds=3):
    if snr_db not in SCHEDULES or type(max_rounds) is not int or not 1 <= max_rounds <= 3:
        raise ValueError('Use SNR -6, 0 or 6 dB and 1 to 3 total rounds.')
    return SCHEDULES[snr_db][:max_rounds]


def run_feedback(expected_crc, schedule, send, decode):
    """send(n) adds n fresh observations; decode() sees accumulated observations.

    send returns incremental sent/received/lost frame counts and data symbols.
    A NACK causes the next send, unless the configured limit was reached.
    The last failed candidate is retained for analysis but is not delivered.
    """
    schedule = tuple(schedule)
    if not schedule or any(type(n) is not int or n < 1 for n in schedule):
        raise ValueError('The schedule must contain positive integer frame counts.')
    if type(expected_crc) is not int or not 0 <= expected_crc <= 0xffffffff:
        raise ValueError('Expected CRC must be an unsigned 32-bit integer.')
    sent = received = lost = symbols = decoder_calls = 0
    trace = []
    candidate = ''
    accepted = False
    for index, frames in enumerate(schedule):
        part = send(frames)
        live, erased = part['received_transmissions'], part['erased_transmissions']
        uses = part['data_complex_channel_uses']
        if live < 0 or erased < 0 or live + erased != frames or uses < 0:
            raise ValueError('Invalid physical-channel accounting.')
        sent += frames
        received += live
        lost += erased
        symbols += uses
        # An entirely erased burst adds no information. Never decode the prior
        # when no frame has arrived, even if a CRC collision would be possible.
        decoded = live > 0
        if decoded:
            candidate = decode()
            if not isinstance(candidate, str):
                raise TypeError('Decoder must return text.')
            decoder_calls += 1
        accepted = bool(received and candidate and text_crc(candidate) == expected_crc)
        will_retry = not accepted and index + 1 < len(schedule)
        trace.append({
            'round': index + 1, 'frames_this_round': frames,
            'received_this_round': live, 'lost_this_round': erased,
            'cumulative_frames': sent, 'cumulative_received': received,
            'cumulative_lost': lost, 'data_complex_channel_uses': uses,
            'cumulative_data_complex_channel_uses': symbols,
            'decoder_called': decoded, 'crc_passed': accepted,
            'feedback': 'ACK' if accepted else 'NACK',
            'retry_triggered': will_retry,
        })
        if accepted:
            break
    return {
        'reconstruction': candidate, 'candidate_reconstruction': candidate,
        'accepted_reconstruction': candidate if accepted else '',
        'delivery_verified': accepted, 'crc_accepted': accepted,
        'status': 'ACK_ACCEPTED' if accepted else 'RETRY_LIMIT_REACHED',
        'physical_transmissions': sent, 'received_transmissions': received,
        'erased_transmissions': lost, 'data_complex_channel_uses': symbols,
        'rounds': len(trace), 'decoder_rounds': decoder_calls,
        'retransmission_requests': sum(t['retry_triggered'] for t in trace),
        'retransmitted_frames': sum(t['frames_this_round'] for t in trace[1:]),
        'feedback_bits': len(trace), 'crc_manifest_bits': 32,
        'gain_manifest_bits': 32, 'forward_control_bits': 64,
        'maximum_frame_budget': sum(schedule), 'round_schedule': list(schedule),
        'trace': trace,
    }
