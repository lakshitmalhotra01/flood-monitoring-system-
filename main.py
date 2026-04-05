from src.data.preprocess import preprocess_images, create_folders


def main():

    print("Flood Detection Pipeline Starting")

    create_folders()

    preprocess_images()

    print("Dataset preprocessing complete")


if __name__ == "__main__":
    main()