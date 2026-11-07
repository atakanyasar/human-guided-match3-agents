#!/usr/bin/env python3
"""Check the running local server, including an idle browser-style connection."""
import json
import socket
from urllib.request import urlopen


def main():
    # A preconnected socket must not monopolize the server's request loop.
    with socket.create_connection(('127.0.0.1',8000),timeout=3):
        with urlopen('http://127.0.0.1:8000/',timeout=3) as response:
            assert response.status==200
            assert b'Royal Garden' in response.read()
        with urlopen('http://127.0.0.1:8000/api/summary',timeout=3) as response:
            data=json.load(response)
            assert 'episodes' in data and 'decisions' in data
    print('PASS: page and API respond while another connection is idle.')


if __name__=='__main__':main()
