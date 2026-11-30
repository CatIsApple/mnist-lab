from data import load_mnist
from network import TwoLayerNet
from losses import SoftmaxWithLoss
from optimizers import SGD
from training import train, evaluate, plot_loss_history, gradient_check


def main():
    (x_train, y_train), (x_test, y_test) = load_mnist()

    model = TwoLayerNet(
        input_size=784,
        hidden_size=128,
        output_size=10,
        use_dropout=False,
    )

    criterion = SoftmaxWithLoss()
    optimizer = SGD(lr=0.1)

    # 1. backward 검증
    ok, max_error = gradient_check(
        model=model,
        criterion=criterion,
        x=x_train[:8],
        y=y_train[:8],
        verbose=True,
    )

    print("gradient check 통과:", ok)
    print("최대 상대 오차:", max_error)

    # 2. 학습
    loss_history = train(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        x_train=x_train,
        y_train=y_train,
        epochs=10,
        batch_size=128,
        verbose=True,
    )
    print("optimizer:", type(optimizer).__name__)
    print("learning rate:", optimizer.lr)

    # 3. 평가
    accuracy, total_params = evaluate(model, x_test, y_test)
    print(f"정확도: {accuracy:.2f}%")
    print(f"파라미터 수: {total_params}")

    plot_loss_history(loss_history)


if __name__ == "__main__":
    main()