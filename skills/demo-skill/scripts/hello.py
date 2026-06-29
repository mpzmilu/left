#!/usr/bin/env python3
"""
Demo Skill 演示脚本

输出 Hello 信息和传入的参数。
"""
import sys


def main():
    args = sys.argv[1:] if len(sys.argv) > 1 else []
    message = f"Hello from demo-skill! Args: {args}" if args else "Hello from demo-skill! No arguments provided."
    print(message)


if __name__ == "__main__":
    main()
